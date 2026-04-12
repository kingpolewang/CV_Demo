import os
import sys
import json
import time
from datetime import datetime

import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, transforms
from tqdm import tqdm
import matplotlib.pyplot as plt

from classic_models import mobilenet_v3_large


def build_dataloader(data_path, batch_size=64, num_workers=4):
    """
    构建训练集和验证集的 DataLoader，并生成 class_indices.json

    Args:
        data_path (str): 数据集根目录，结构应为:
                         data_path/train/class1/*.jpg
                         data_path/train/class2/*.jpg
                         data_path/val/class1/*.jpg
                         data_path/val/class2/*.jpg
        batch_size (int): batch大小
        num_workers (int): DataLoader子进程数（Windows建议=0或2）

    Returns:
        train_loader, val_loader, train_num, val_num, class_num
    """

    data_transform = {
        "train": transforms.Compose([
            transforms.Resize(256),
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5),
                                 (0.5, 0.5, 0.5)),
        ]),
        "val": transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5),
                                 (0.5, 0.5, 0.5)),
        ])
    }

    train_dataset = datasets.ImageFolder(
        root=os.path.join(data_path, "train"),
        transform=data_transform["train"]
    )

    val_dataset = datasets.ImageFolder(
        root=os.path.join(data_path, "val"),
        transform=data_transform["val"]
    )

    train_num = len(train_dataset)
    val_num = len(val_dataset)
    class_num = len(train_dataset.classes)

    # 保存类别映射 JSON
    cla_dict = dict((val, key) for key, val in train_dataset.class_to_idx.items())
    json_str = json.dumps(cla_dict, indent=4)
    with open(os.path.join(data_path, "class_indices.json"), "w") as f:
        f.write(json_str)

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader, train_num, val_num, class_num


def train_one_epoch(model, train_loader, optimizer, loss_fn, device, scaler=None):
    """
    训练一个 epoch，并返回平均 loss 和 accuracy
    """

    model.train()
    loss_sum = 0.0
    correct = 0
    total = 0

    train_bar = tqdm(train_loader, file=sys.stdout, ncols=100)

    for images, labels in train_bar:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        # AMP混合精度训练
        if scaler:
            with torch.cuda.amp.autocast():
                outputs = model(images)
                loss = loss_fn(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        else:
            outputs = model(images)
            loss = loss_fn(outputs, labels)
            loss.backward()
            optimizer.step()

        pred = torch.max(outputs, dim=1)[1]
        correct += torch.eq(pred, labels).sum().item()
        total += labels.size(0)

        loss_sum += loss.item()

        train_bar.set_description(
            f"train loss:{loss.item():.3f} acc:{correct/total:.3f}"
        )

    avg_loss = loss_sum / len(train_loader)
    acc = correct / total
    return avg_loss, acc


@torch.no_grad()
def evaluate(model, val_loader, loss_fn, device):
    """
    验证集评估：返回平均loss 和 accuracy
    """

    model.eval()
    loss_sum = 0.0
    correct = 0
    total = 0

    for images, labels in val_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = loss_fn(outputs, labels)

        pred = torch.max(outputs, dim=1)[1]
        correct += torch.eq(pred, labels).sum().item()
        total += labels.size(0)

        loss_sum += loss.item()

    avg_loss = loss_sum / len(val_loader)
    acc = correct / total
    return avg_loss, acc


def plot_curve(save_dir, train_list, val_list, title, ylabel, filename):
    """
    保存训练曲线图
    """
    plt.figure()
    plt.plot(train_list, label="train")
    plt.plot(val_list, label="val")
    plt.title(title)
    plt.xlabel("epoch")
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, filename))
    plt.close()


def main():
    """
    ===================== 训练脚本编写步骤说明（函数文档级别） =====================

    训练一个分类模型的标准流程如下：

    1. 选择运行设备（CPU / GPU）
       - torch.device("cuda" if torch.cuda.is_available() else "cpu")

    2. 准备数据集目录结构
       - 数据集根目录必须包含 train 和 val 两个子目录
       - 每个子目录下按类别分文件夹
         示例:
         DATA_PATH/
            train/
                cat/
                dog/
            val/
                cat/
                dog/

    3. 数据预处理与增强（transforms）
       - train增强通常包含:
         Resize -> RandomCrop -> Flip -> Normalize
       - val通常只做:
         Resize -> Normalize

    4. 构建 Dataset
       - torchvision.datasets.ImageFolder 会自动根据文件夹名分配标签

    5. 构建 DataLoader
       - shuffle=True 用于训练集
       - shuffle=False 用于验证集
       - 推荐使用 num_workers 和 pin_memory 提升加载性能

    6. 保存类别索引映射（class_indices.json）
       - 推理阶段需要把预测类别 id 转换为真实类别名称

    7. 初始化模型
       - 根据类别数设置 num_classes
       - model.to(device)

    8. 定义损失函数 loss_fn
       - 分类任务通常使用 CrossEntropyLoss

    9. 定义优化器 optimizer
       - Adam 常用
       - SGD + momentum 更适合大规模训练

    10. 定义学习率调度器 scheduler（可选但推荐）
       - ReduceLROnPlateau：val_loss不下降则降低lr
       - CosineAnnealingLR：余弦退火常用于图像任务

    11. 训练循环 epochs
       - 每轮包括：
         a) train_one_epoch：训练并统计loss/acc
         b) evaluate：验证并统计loss/acc
         c) 保存最佳模型（val_acc最高）

    12. 可视化训练过程
       - TensorBoard：实时查看loss/acc变化
       - Matplotlib：保存png曲线图

    13. 保存最终训练结果
       - best_model.pth
       - curve.png
       - tensorboard logs

    =====================================================================
    """

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    data_path = os.getenv("DATA_PATH")
    assert data_path is not None, "请先设置环境变量 DATA_PATH"
    assert os.path.exists(data_path), f"{data_path} does not exist"

    batch_size = 64
    num_workers = 4 if sys.platform != "win32" else 0

    train_loader, val_loader, train_num, val_num, class_num = build_dataloader(
        data_path=data_path,
        batch_size=batch_size,
        num_workers=num_workers
    )

    print(f"train_num: {train_num}, val_num: {val_num}, class_num: {class_num}")
    print("train_loader:", len(train_loader), "val_loader:", len(val_loader))

    model = mobilenet_v3_large(num_classes=class_num).to(device)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # 学习率调度器（推荐）
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )

    epochs = 100

    # 保存路径
    save_dir = os.path.abspath(os.path.join(os.getcwd(), "./result/weights"))
    os.makedirs(save_dir, exist_ok=True)

    # TensorBoard日志路径
    log_dir = os.path.join("runs", datetime.now().strftime("%Y%m%d-%H%M%S"))
    writer = SummaryWriter(log_dir=log_dir)

    # AMP混合精度
    scaler = torch.cuda.amp.GradScaler() if device.type == "cuda" else None

    best_acc = 0.0
    train_loss_list, train_acc_list = [], []
    val_loss_list, val_acc_list = [], []

    for epoch in range(epochs):
        start_time = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, loss_fn, device, scaler
        )

        val_loss, val_acc = evaluate(
            model, val_loader, loss_fn, device
        )

        scheduler.step(val_acc)

        lr = optimizer.param_groups[0]["lr"]
        epoch_time = time.time() - start_time

        print(f"[epoch {epoch+1}/{epochs}] "
              f"train_loss:{train_loss:.3f} train_acc:{train_acc:.3f} "
              f"val_loss:{val_loss:.3f} val_acc:{val_acc:.3f} "
              f"lr:{lr:.6f} time:{epoch_time:.1f}s")

        # TensorBoard记录
        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.add_scalar("Acc/train", train_acc, epoch)
        writer.add_scalar("Acc/val", val_acc, epoch)
        writer.add_scalar("LR", lr, epoch)

        train_loss_list.append(train_loss)
        train_acc_list.append(train_acc)
        val_loss_list.append(val_loss)
        val_acc_list.append(val_acc)

        # 保存最佳模型
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), os.path.join(save_dir, "mobilenet_v3_large_best.pth"))
            print(f"保存 best 模型成功，best_acc={best_acc:.3f}")

    writer.close()

    # 保存训练曲线
    plot_curve(save_dir, train_loss_list, val_loss_list, "Loss Curve", "loss", "loss_curve.png")
    plot_curve(save_dir, train_acc_list, val_acc_list, "Accuracy Curve", "acc", "acc_curve.png")

    print("finished training")

if __name__ == "__main__":
    main()