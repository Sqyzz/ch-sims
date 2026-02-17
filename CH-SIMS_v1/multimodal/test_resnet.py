import os

import librosa
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torchaudio
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from transformers import BertTokenizer, BertModel


# 定义数据集类
class MultimodalDataset(Dataset):
    def __init__(self, data, local_dir, transform=None):
        self.data = data
        self.video_dir = local_dir
        self.audio_dir = local_dir
        self.transform = transform
        self.tokenizer = BertTokenizer.from_pretrained('bert-base-chinese')

        # 定义标签映射
        self.label_mapping = {
            "Positive": 0,
            "Neutral": 1,
            "Negative": 2
        }

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        video_id = str(self.data.iloc[idx, 0])
        clip_id = str(self.data.iloc[idx, 1])
        text = self.data.iloc[idx, 2]
        label = self.data.iloc[idx, 7]

        # 将字符串标签映射为整数
        label = self.label_mapping.get(label, -1)  # 如果标签不在映射中，返回 -1
        if label == -1:
            raise ValueError(f"Unknown label: {label}")

        # 视频帧路径
        frame_dir = os.path.join(self.video_dir, video_id, clip_id, 'frames')
        frame_files = sorted(os.listdir(frame_dir))  # 获取所有帧文件并排序
        frames = []
        for frame_file in frame_files:
            frame_path = os.path.join(frame_dir, frame_file)
            frame = Image.open(frame_path)
            if self.transform:
                frame = self.transform(frame)
            frames.append(frame)

        # 如果没有帧，抛出异常
        if not frames:
            raise ValueError(f"No frames found in {frame_dir}")

        # 将所有帧通过 torch.stack 拼接成一个张量
        video_frames = torch.stack(frames)

        audio_path = os.path.join(self.audio_dir, video_id, clip_id, 'audio/audio.wav')
        audio, sr = librosa.load(audio_path, sr=16000)  # 使用16kHz采样率
        audio = torch.tensor(audio, dtype=torch.float32)

        # 确保音频长度一致
        max_length = 16000  # 定义一个固定长度
        if len(audio) > max_length:
            audio = audio[:max_length]  # 截断
        elif len(audio) < max_length:
            padding = torch.zeros(max_length - len(audio))  # 填充
            audio = torch.cat((audio, padding))

        # 确保音频数据是一维张量 [time]
        if audio.dim() != 1:
            audio = audio.squeeze()  # 去掉多余的维度

        # 文本处理
        inputs = self.tokenizer(text, return_tensors='pt', max_length=512, truncation=True, padding='max_length')
        input_ids = inputs['input_ids'].squeeze(0)
        attention_mask = inputs['attention_mask'].squeeze(0)

        return {
            'video': video_frames,  # 视频帧
            'audio': audio,
            'text': input_ids,
            'attention_mask': attention_mask,
            'label': torch.tensor(label, dtype=torch.long)
        }

# 自定义 collate_fn
def custom_collate_fn(batch):
    video = [item['video'] for item in batch]  # 视频帧作为列表
    audio = torch.stack([item['audio'] for item in batch])  # 音频
    text = torch.stack([item['text'] for item in batch])  # 文本
    attention_mask = torch.stack([item['attention_mask'] for item in batch])  # 注意力掩码
    label = torch.stack([item['label'] for item in batch])  # 标签

    return {
        'video': video,
        'audio': audio,
        'text': text,
        'attention_mask': attention_mask,
        'label': label
    }

# 定义模型
class MultimodalModel(nn.Module):
    def __init__(self, drop_rate=0.5):
        super(MultimodalModel, self).__init__()
        # 替换为 ResNet18 模型
        self.video_encoder = models.resnet18(pretrained=True)  # 使用预训练的 ResNet18
        video_feature_dim = self.video_encoder.fc.in_features
        self.video_encoder.fc = nn.Identity()  # 移除最后的全连接层

        # 添加时间池化层
        self.video_time_pooling = nn.AdaptiveAvgPool1d(1)  # 对时间维度进行全局平均池化
        self.video_dropout = nn.Dropout(drop_rate)
        self.video_classifier = nn.Linear(video_feature_dim, 3)  # 修改为 ResNet18 的特征维度

        # 音频特征提取器
        bundle = torchaudio.pipelines.WAV2VEC2_BASE
        self.audio_encoder = bundle.get_model()
        self.audio_transform = torchaudio.transforms.Resample(orig_freq=16000, new_freq=16000)
        self.audio_dropout = nn.Dropout(drop_rate)
        self.audio_classifier = nn.Linear(768, 3)  # 音频分类器

        # 文本特征提取器
        self.text_encoder = BertModel.from_pretrained('bert-base-chinese')
        self.text_dropout = nn.Dropout(drop_rate)
        self.text_classifier = nn.Linear(768, 3)  # 文本分类器

        # 决策融合层
        self.fusion_weights = nn.Parameter(torch.tensor([1.0, 1.0, 1.0]))
        self.fusion_dropout = nn.Dropout(drop_rate)  # 在融合层添加 Dropout

    def forward(self, video, audio, text, attention_mask):
        # 处理视频帧
        batch_size = len(video)
        video_features = []
        for frames in video:
            num_frames = frames.size(0)
            frames = frames.view(-1, 3, 224, 224)  # 展平为 [num_frames, 3, 224, 224]
            frame_features = self.video_encoder(frames)  # 提取帧特征
            frame_features = frame_features.view(num_frames, -1)  # [num_frames, features]
            frame_features = self.video_time_pooling(frame_features.permute(1, 0)).squeeze(-1)  # 时间池化
            video_features.append(frame_features)
        video_features = torch.stack(video_features)  # [batch_size, features]
        video_output = self.video_classifier(video_features)

        # 提取音频特征
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
        audio_outputs = self.audio_encoder(audio)
        audio_features = audio_outputs[0].mean(dim=1)  # 聚合时间维度
        audio_output = self.audio_classifier(audio_features)

        # 提取文本特征
        if text.dim() != 2:
            text = text.unsqueeze(0)
        if attention_mask.dim() != 2:
            attention_mask = attention_mask.unsqueeze(0)

        text_outputs = self.text_encoder(text, attention_mask=attention_mask)
        text_features = text_outputs.pooler_output
        text_output = self.text_classifier(text_features)

        # 晚期融合：加权平均
        outputs = torch.stack([video_output, audio_output, text_output], dim=0)
        fused_output = torch.sum(outputs * self.fusion_weights.unsqueeze(1).unsqueeze(2), dim=0)

        return fused_output

# 数据预处理
transform = transforms.Compose([
    transforms.RandomResizedCrop((224, 224), scale=(0.8, 1.0)),  # 随机裁剪，增加多样性
    transforms.RandomHorizontalFlip(p=0.5),  # 随机水平翻转
    transforms.RandomRotation(degrees=15),  # 随机旋转 ±15 度
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),  # 随机调整颜色
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 数据加载
csv_file = 'meta.csv'  # 替换为你的CSV文件路径
data = pd.read_csv(csv_file, dtype={'video_id': str, 'clip_id': str, 'annotation': str})

# 根据mode列划分数据集
train_data = data[data["mode"] == "train"]
val_data = data[data["mode"] == "valid"]
test_data = data[data["mode"] == "test"]
print('train_data:', len(train_data))
print('val_data:', len(val_data))
print('test_data:', len(test_data))

local_dir = 'Processed'  # 替换为视频帧存储的根目录
# 数据集实例化
train_dataset = MultimodalDataset(train_data, local_dir, transform=transform)
val_dataset = MultimodalDataset(val_data, local_dir, transform=transform)
test_dataset = MultimodalDataset(test_data, local_dir, transform=transform)

# 数据加载器
train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, collate_fn=custom_collate_fn)
val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, collate_fn=custom_collate_fn)
test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False, collate_fn=custom_collate_fn)

# 模型训练
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = MultimodalModel().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-5, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=2, verbose=True)

# 训练和验证函数
def train(model, dataloader, optimizer, criterion, device):
    model.train()
    running_loss = 0.0
    for batch in dataloader:
        video = [v.to(device).float() for v in batch['video']]  # 视频帧是列表
        audio = batch['audio'].to(device).float()
        text = batch['text'].to(device).long()
        attention_mask = batch['attention_mask'].to(device).long()
        label = batch['label'].to(device).long()
        optimizer.zero_grad()
        outputs = model(video, audio, text, attention_mask)
        loss = criterion(outputs, label)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    epoch_loss = running_loss / len(dataloader)
    return epoch_loss

def validate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in dataloader:
            video = [v.to(device).float() for v in batch['video']]  # 视频帧是列表
            audio = batch['audio'].to(device).float()
            text = batch['text'].to(device).long()
            attention_mask = batch['attention_mask'].to(device).long()
            label = batch['label'].to(device).long()

            outputs = model(video, audio, text, attention_mask)
            loss = criterion(outputs, label)
            running_loss += loss.item()

            # 计算准确率
            _, predicted = torch.max(outputs, 1)
            total += label.size(0)
            correct += (predicted == label).sum().item()

    epoch_loss = running_loss / len(dataloader)
    accuracy = 100 * correct / total  # 准确率（百分比）
    return epoch_loss, accuracy

# 主训练循环
num_epochs = 10
for epoch in range(num_epochs):
    train_loss = train(model, train_loader, optimizer, criterion, device)
    val_loss, acc = validate(model, val_loader, criterion, device)
    scheduler.step(val_loss)
    print(f'Epoch [{epoch + 1}/{num_epochs}] - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val Accuracy: {acc:.4f}%')
    # 输出当前的融合权重
    fusion_weights = model.fusion_weights.detach().cpu().numpy()  # 转换为 NumPy 数组以便打印
    print(f"Fusion Weights: Video={fusion_weights[0]:.4f}, Audio={fusion_weights[1]:.4f}, Text={fusion_weights[2]:.4f}")

# 测试模型
def test(model, dataloader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in dataloader:
            video = [v.to(device).float() for v in batch['video']]  # 视频帧是列表
            audio = batch['audio'].to(device).float()
            text = batch['text'].to(device).long()
            attention_mask = batch['attention_mask'].to(device).long()
            label = batch['label'].to(device).long()

            outputs = model(video, audio, text, attention_mask)
            _, predicted = torch.max(outputs, 1)
            total += label.size(0)
            correct += (predicted == label).sum().item()
    accuracy = 100 * correct / total
    return accuracy

test_accuracy = test(model, test_loader, device)
print(f'Test Accuracy: {test_accuracy:.2f}%')

# 模型保存
torch.save(model.state_dict(), 'multimodal_model.pth')