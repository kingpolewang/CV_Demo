import json
import os
import sys

import torch
from torchvision import transforms
from torchvision import datasets
from tqdm import tqdm

from classic_models import mobilenet_v3_large


def main():
    """
    1.选取设备
    2.加载数据并  数据预处理和增强--
    """
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    data_path = os.getenv("DATA_PATH")
    assert os.path.exists(data_path), f"{data_path} does not exist"
    #数据预处理和增强
    data_transform = {
       "train": transforms.Compose([
            transforms.Resize(224),
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),      #以50%的概率将图像左右翻转
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]),
        "val": transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])
    }

    # ImageFolder会自动按照文件夹名称为图像分类，将每个子文件夹作为一个类别，并读取其中所有图像，返回对应的图像数据和类别标签
    train_dataset = datasets.ImageFolder(root=os.path.join(data_path, "train"), transform=data_transform["train"])
    validate_dataset = datasets.ImageFolder(root=os.path.join(data_path, "val"), transform=data_transform["val"])
    train_num = len(train_dataset)
    validate_num = len(validate_dataset)
    print(f"train_num: {train_num}, validate_num: {validate_num}")
    flower_list = train_dataset.class_to_idx
    cla_dict = dict((val,key) for key,val in flower_list.items())
    # 将字典转换为 JSON 格式字符串
    json_str = json.dumps(cla_dict, indent=4)
    with open(os.path.join(data_path, 'class_indices.json'), "w") as f:
        f.write(json_str)
    batch_size = 64
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = torch.utils.data.DataLoader(validate_dataset, batch_size=batch_size, shuffle=False)
    print("train_loader: ", len(train_loader)  , "    val_loader: ", len(val_loader))

    #实例化模型，送进设备
    net = mobilenet_v3_large(num_classes=len(flower_list))
    net.to(device)

    #指定损失函数，优化器，训练迭代轮数，训练权重存储位置
    loss_fn = torch.nn.CrossEntropyLoss()       #交叉熵损失函数
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
    epochs = 100
    #   os.getcwd() 获取当前工作目录   os.path.abspath(...)   规范化路径，解析 ./ 符号
    save_path = os.path.abspath(os.path.join(os.getcwd(), "./result/weights"))
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    best_acc = 0.0
    for epoch in range(epochs):
        net.train()
                #在指定设备上创建一个包含单个元素 0 的张量
        acc_num = torch.zeros(1).to(device)         #预测正确的数量
        sample_num = 0              #记录训练了多少个样本
        #带进度条的可迭代对象
        train_bar = tqdm(train_loader,file=sys.stdout,ncols=100)
        for data in train_bar:
            images, labels = data          # 解包：图像和标签
            sample_num += images.shape[0]       #[64,3,224,224]  images.shape[0] 表示批次大小（batch size），即当前这一个 batch 中包含的图片张数。
            optimizer.zero_grad()           # 清空梯度缓存
            outputs = net(images.to(device))    #前向传播，输出shape:[batch_size, num_classes]
            pred_class = torch.max(outputs, dim=1)[1]  # torch.max 返回值是一个tuple，第一个元素是max值，第二个元素是max值的索引。
            acc_num += torch.eq(pred_class, labels.to(device)).sum()
            loss = loss_fn(outputs, labels.to(device)).sum()   # 计算损失并求和
            loss.backward()
            optimizer.step()

            train_acc = acc_num.item() / sample_num
            train_bar.desc =f"train epoch[{epoch + 1}/{epochs}] loss: {loss.item():.4f}"
        net.eval()      #将模型设置为评估模式
        acc_num = 0.0   #初始化累计正确预测的样本数
        with torch.no_grad():
            for data in val_loader:
                val_images, val_labels = data
                outputs = net(val_images.to(device))
                predict_y = torch.max(outputs, dim=1)[1]
                acc_num += torch.eq(predict_y, val_labels.to(device)).sum().item()
        val_acc = acc_num / validate_num
        print(f"[epoch  {epoch+1}]  train_loss: {loss.item():.3f}  train_acc: {train_acc:.3f}  val_acc: {val_acc:.3f}")
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(net.state_dict(), os.path.join(save_path,"mobilenet_v3_large.pth"))

        train_acc = 0.0
        val_acc = 0.0
    print("finished training")
if __name__ == '__main__':
    main()






