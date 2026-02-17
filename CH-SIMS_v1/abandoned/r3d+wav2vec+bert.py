import os

import cv2
import librosa
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torchaudio
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models.video import r3d_18
from transformers import BertTokenizer, BertModel


# 定义数据集类
class MultimodalDataset(Dataset):
    def __init__(self, data, local_dir,processed_dir, transform=None):
        self.data = data
        self.video_dir = local_dir
        self.audio_dir = processed_dir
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
        video_path = os.path.join(self.video_dir, video_id, f'{clip_id}.mp4')

        # 使用 opencv 读取视频帧
        cap =  cv2.VideoCapture(video_path)
        frames = []
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print(f"Failed to read frame from {video_path}")
                cap.release()
                return None  # 如果读取失败，返回 None
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # 将 BGR 转换为 RGB
            frame = Image.fromarray(frame)  # 转换为 PIL 图像
            if self.transform:
                frame = self.transform(frame)
            frames.append(frame)
        cap.release()

        # 固定帧数
        fixed_frame_count = 25
        if len(frames) > fixed_frame_count:
            # 如果帧数过多，均匀采样
            frames = frames[::len(frames) // fixed_frame_count]
            frames = frames[:fixed_frame_count]
        elif len(frames) < fixed_frame_count:
            # 如果帧数不足，重复填充
            frames += [frames[-1]] * (fixed_frame_count - len(frames))

        video = torch.stack(frames, dim=0)  # [T, C, H, W]
        # 调整维度顺序为 [C, T, H, W]
        video = video.permute(1, 0, 2, 3)  # 将通道维度移到前面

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
            'video': video,
            'audio': audio,
            'text': input_ids,
            'attention_mask': attention_mask,
            'label': torch.tensor(label, dtype=torch.long)
        }

# 定义模型
class MultimodalModel(nn.Module):
    def __init__(self):
        super(MultimodalModel, self).__init__()
        # 替换为3D ResNet模型
        self.video_encoder = r3d_18(pretrained=True)  # 使用预训练的3D ResNet
        num_features = self.video_encoder.fc.in_features  # 保存in_features的值
        self.video_encoder.fc = nn.Identity()  # 移除最后的分类头
        self.video_classifier = nn.Linear(num_features, 3)  # 根据3D ResNet的输出特征维度调整

        # 音频特征提取器
        bundle = torchaudio.pipelines.WAV2VEC2_BASE
        self.audio_encoder = bundle.get_model()
        self.audio_transform = torchaudio.transforms.Resample(orig_freq=16000, new_freq=16000)
        self.audio_classifier = nn.Linear(768, 3)  # 音频分类器

        # 文本特征提取器
        self.text_encoder = BertModel.from_pretrained('bert-base-chinese')
        self.text_classifier = nn.Linear(768, 3)  # 文本分类器

        # 决策融合层
        self.fusion_weights = nn.Parameter(torch.tensor([1.0, 1.0, 1.0]))

    def forward(self, video, audio, text, attention_mask):
        # 提取视频特征
        video_features = self.video_encoder(video)  # 输出形状: [batch_size, 512]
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

transform = transforms.Compose([
    # transforms.RandomResizedCrop((224, 224), scale=(0.8, 1.0)),  # 随机裁剪，增加多样性
    transforms.Resize((224, 224)),
    # transforms.RandomHorizontalFlip(p=0.5),  # 随机水平翻转
    # transforms.RandomRotation(degrees=15),  # 随机旋转 ±15 度
    # transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),  # 随机调整颜色
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 数据加载
csv_file = 'meta.csv'  # 替换为你的CSV文件路径
data = pd.read_csv(csv_file, nrows=3000, dtype={'video_id': str, 'clip_id': str, 'annotation': str})

# 根据mode列划分数据集
train_data = data[data["mode"] == "train"]
val_data = data[data["mode"] == "valid"]
test_data = data[data["mode"] == "test"]
print('train_data:', len(train_data))
print('val_data', len(val_data))
print('test_data', len(test_data))

local_dir = 'Raw'  # 替换为视频帧存储的根目录
processed_dir = 'Processed'
# 数据集实例化
train_dataset = MultimodalDataset(train_data, local_dir,processed_dir, transform=transform)
val_dataset = MultimodalDataset(val_data, local_dir,processed_dir, transform=transform)
test_dataset = MultimodalDataset(test_data, local_dir,processed_dir, transform=transform)

def custom_collate_fn(batch):
    # 过滤掉 None 的样本
    batch = [item for item in batch if item is not None]
    if len(batch) == 0:  # 如果批次中没有有效样本，返回一个空的批次
        return None
    # 使用默认的 collate_fn 处理剩余的有效样本
    return torch.utils.data.dataloader.default_collate(batch)

# 在 DataLoader 中使用自定义的 collate_fn
train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, pin_memory=True, collate_fn=custom_collate_fn)
val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, pin_memory=True, collate_fn=custom_collate_fn)
test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, pin_memory=True, collate_fn=custom_collate_fn)

# 模型训练
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = MultimodalModel().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-5)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=2, verbose=True)

# 训练和验证函数
def train(model, dataloader, optimizer, criterion, device):
    model.train()
    running_loss = 0.0
    for batch in dataloader:
        if batch is None:  # 如果批次为空，跳过
            continue
        video = batch['video'].to(device).float()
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
    with torch.no_grad():
        for batch in dataloader:
            if batch is None:  # 如果批次为空，跳过
                continue
            video = batch['video'].to(device).float()
            audio = batch['audio'].to(device).float()
            text = batch['text'].to(device).long()
            attention_mask = batch['attention_mask'].to(device).long()
            label = batch['label'].to(device).long()

            outputs = model(video, audio, text, attention_mask)
            loss = criterion(outputs, label)
            running_loss += loss.item()
    epoch_loss = running_loss / len(dataloader)
    return epoch_loss

# 主训练循环
num_epochs = 10
for epoch in range(num_epochs):
    train_loss = train(model, train_loader, optimizer, criterion, device)
    val_loss = validate(model, val_loader, criterion, device)
    scheduler.step(val_loss)
    print(f'Epoch [{epoch + 1}/{num_epochs}] - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')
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
            video = batch['video'].to(device).float()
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