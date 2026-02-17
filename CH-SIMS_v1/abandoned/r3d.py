import os

import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.io import read_video
from torchvision.models.video import r3d_18


class VideoTransform:
    def __init__(self):
        # 定义单帧图像的归一化参数
        self.normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    def __call__(self, video):
        # 对视频的每一帧应用归一化
        normalized_frames = [self.normalize(frame) for frame in video]
        return torch.stack(normalized_frames, dim=0)  # 将帧堆叠回视频张量

# 数据集类
from torchvision.transforms.functional import resize

class MultiModalDataset(Dataset):
    def __init__(self, data, root_dir, transform=None, max_frames=32, resize_shape=(1280, 720)):
        """
        data: 包含视频信息和标签的DataFrame
        root_dir: 视频存储的根目录
        transform: 视频预处理变换
        max_frames: 固定帧数
        resize_shape: 目标分辨率
        """
        self.data = data
        self.root_dir = root_dir
        self.transform = transform
        self.annotation_map = {"Positive": 0, "Negative": 2, "Neutral": 1}  # 标注映射
        self.max_frames = max_frames
        self.resize_shape = resize_shape  # 目标分辨率

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        video_path = os.path.join(self.root_dir, row["video_id"], f"{row['clip_id']}.mp4")
        labels = torch.tensor([row["label"], row["label_T"], row["label_A"], row["label_V"]], dtype=torch.float32)
        annotation = self.annotation_map[row["annotation"]]

        # 加载视频
        video, _, _ = read_video(video_path, pts_unit="sec")
        video = video.permute(0, 3, 1, 2).float() / 255.0  # 转换为 [T, C, H, W]

        # 调整视频帧的分辨率
        video = torch.stack([resize(frame, self.resize_shape) for frame in video], dim=0)

        # 裁剪或填充视频帧
        if video.size(0) > self.max_frames:
            video = video[:self.max_frames]  # 如果帧数过多，裁剪到最大帧数
        else:
            padding = torch.zeros(self.max_frames - video.size(0), video.size(1), self.resize_shape[0], self.resize_shape[1])
            video = torch.cat([video, padding], dim=0)  # 如果帧数不足，填充零

        # 应用自定义的 VideoTransform
        if self.transform:
            video = self.transform(video)

        # 调整维度顺序为 [C, T, H, W]
        video = video.permute(1, 0, 2, 3)  # [C, T, H, W]

        return {"video": video, "labels": labels, "annotation": annotation}

# 数据预处理
transform = VideoTransform()

# 读取CSV文件并加载数据
csv_file = "meta.csv"  # CSV文件路径
root_dir = "Raw"  # 视频存储的根目录

# 加载数据
data = pd.read_csv(csv_file,nrows=10,dtype={'clip_id':str})

# 根据mode列划分数据集
train_data = data[data["mode"] == "train"]
val_data = data[data["mode"] == "valid"]
test_data = data[data["mode"] == "test"]

# 创建数据集
train_dataset = MultiModalDataset(train_data, root_dir, transform=transform)
val_dataset = MultiModalDataset(val_data, root_dir, transform=transform)
test_dataset = MultiModalDataset(test_data, root_dir, transform=transform)

# 创建数据加载器
train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

class MultiModalModel(nn.Module):
    def __init__(self):
        super(MultiModalModel, self).__init__()
        # 视频特征提取模块（使用预训练的3D ResNet）
        self.video_feature_extractor = r3d_18(pretrained=True)
        self.video_feature_extractor.fc = nn.Linear(self.video_feature_extractor.fc.in_features, 128)  # 替换全连接层

        # 标签特征处理模块
        self.label_fc = nn.Linear(4, 128)  # 4个标签输入

        # 融合模块
        self.fusion_fc = nn.Linear(256, 128)  # 视频特征和标签特征融合
        self.classifier = nn.Linear(128, 3)  # 输出分类结果

    def forward(self, video, labels):
        video_features = self.video_feature_extractor(video)
        label_features = self.label_fc(labels)

        # 特征融合
        combined_features = torch.cat((video_features, label_features), dim=1)
        combined_features = self.fusion_fc(combined_features)

        # 分类
        output = self.classifier(combined_features)
        return output

# 初始化模型、损失函数和优化器
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = MultiModalModel().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 训练过程
def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=10):
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            video = batch["video"].to(device)
            labels = batch["labels"].to(device)
            annotation = batch["annotation"].to(device)

            optimizer.zero_grad()
            outputs = model(video, labels)
            loss = criterion(outputs, annotation)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch {epoch + 1}/{num_epochs}, Loss: {running_loss / len(train_loader):.4f}")

        # 验证过程
        model.eval()
        val_loss = 0.0
        correct = 0
        with torch.no_grad():
            for batch in val_loader:
                video = batch["video"].to(device)
                labels = batch["labels"].to(device)
                annotation = batch["annotation"].to(device)

                outputs = model(video, labels)
                loss = criterion(outputs, annotation)
                val_loss += loss.item()

                _, predicted = torch.max(outputs, 1)
                correct += (predicted == annotation).sum().item()

        accuracy = correct / len(val_loader)
        print(f"Validation Loss: {val_loss / len(val_loader):.4f}, Accuracy: {accuracy:.4f}")

# 开始训练
train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=10)

# 测试过程
def test_model(model, test_loader):
    model.eval()
    correct = 0
    all_predictions = []
    all_labels = []
    with torch.no_grad():
        for batch in test_loader:
            video = batch["video"].to(device)
            labels = batch["labels"].to(device)
            annotation = batch["annotation"].to(device)

            outputs = model(video, labels)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == annotation).sum().item()

            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(annotation.cpu().numpy())

    accuracy = correct / len(test_dataset)
    print(f"Test Accuracy: {accuracy:.4f}")
    print(f"Classification Report:\n{accuracy_score(all_labels, all_predictions, average=None)}")

# 在测试集上进行测试
test_model(model, test_loader)