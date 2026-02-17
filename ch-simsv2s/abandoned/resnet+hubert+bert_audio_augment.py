import os
import random

import librosa
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torchaudio
from PIL import Image
from sklearn.metrics import f1_score  # 导入 F1 指标计算函数
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from transformers import BertTokenizer, BertModel, HubertModel


# 定义数据集类
class MultimodalDataset(Dataset):
    def __init__(self, data, local_dir, transform=None, augment=False):
        self.data = data
        self.video_dir = local_dir
        self.audio_dir = local_dir
        self.transform = transform
        self.tokenizer = BertTokenizer.from_pretrained('bert-base-chinese')
        self.augment = augment  # 是否启用音频数据增强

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
        frame_files = os.listdir(frame_dir)
        frame_path = os.path.join(frame_dir, random.choice(frame_files))
        frame = Image.open(frame_path)
        if self.transform:
            frame = self.transform(frame)

        audio_path = os.path.join(self.audio_dir, video_id, clip_id, 'audio/audio.wav')
        audio, sr = librosa.load(audio_path, sr=16000)  # 使用16kHz采样率
        audio = torch.tensor(audio, dtype=torch.float32)

        # 音频数据增强
        if self.augment:
            audio = self.apply_audio_augmentation(audio, sr)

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
            'video': frame,
            'audio': audio,
            'text': input_ids,
            'attention_mask': attention_mask,
            'label': torch.tensor(label, dtype=torch.long)
        }

    def apply_audio_augmentation(self, audio, sr):
        """应用音频数据增强"""
        if random.random() < 0.5:  # 50% 概率添加高斯噪声
            noise_factor = 0.01
            noise = torch.randn_like(audio) * noise_factor
            audio = audio + noise

        if random.random() < 0.5:  # 50% 概率进行时间拉伸
            stretch_rate = random.uniform(0.8, 1.2)
            audio = librosa.effects.time_stretch(audio.numpy(), rate=stretch_rate)
            audio = torch.tensor(audio, dtype=torch.float32)

        if random.random() < 0.5:  # 50% 概率进行音高变换
            pitch_shift_steps = random.randint(-2, 2)
            audio = librosa.effects.pitch_shift(audio.numpy(), sr=sr, n_steps=pitch_shift_steps)
            audio = torch.tensor(audio, dtype=torch.float32)

        if random.random() < 0.5:  # 50% 概率进行随机位移
            shift = random.randint(-1000, 1000)
            audio = torch.roll(audio, shifts=shift)

        return audio

# 定义模型
class MultimodalModel(nn.Module):
    def __init__(self, drop_rate=0.7):
        super(MultimodalModel, self).__init__()
        # 视频特征提取器
        self.video_encoder = models.resnet18(pretrained=True)
        self.video_encoder.fc = nn.Identity()  # 移除最后的全连接层
        self.video_classifier = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(drop_rate),  # 添加 Dropout
            nn.Linear(128, 3)
        )

        # 音频特征提取器
        self.audio_encoder = HubertModel.from_pretrained("xmj2002/hubert-base-ch-speech-emotion-recognition")  # 使用预训练的中文 HuBERT 模型[^1^][^4^]
        self.audio_transform = torchaudio.transforms.Resample(orig_freq=16000, new_freq=16000)  # 根据需要调整采样率
        self.audio_classifier = nn.Sequential(
            nn.Linear(768, 128),
            nn.ReLU(),
            nn.Dropout(drop_rate),  # 添加 Dropout
            nn.Linear(128, 3)
        )

        # 文本特征提取器
        self.text_encoder = BertModel.from_pretrained('bert-base-chinese')
        self.text_classifier = nn.Sequential(
            nn.Linear(768, 128),
            nn.ReLU(),
            nn.Dropout(drop_rate),  # 添加 Dropout
            nn.Linear(128, 3)
        )

        # 决策融合层（可选：加权平均或投票）
        self.fusion_weights = nn.Parameter(torch.tensor([1.0, 1.0, 1.0]))  # 初始化为等权重

    def forward(self, video, audio, text, attention_mask):
        # 提取视频特征
        video_features = self.video_encoder(video)  # 输出形状: [1, 512]
        if video_features.dim() == 1:
            video_features = video_features.unsqueeze(0)  # 确保是二维的
        video_output = self.video_classifier(video_features)

        # 提取音频特征
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)  # 确保音频数据是二维的 [batch_size, time]
        audio_outputs = self.audio_encoder(audio)
        audio_features = audio_outputs.last_hidden_state.mean(dim=1)  # 聚合时间维度，形状: [batch_size, feature_dim]
        if audio_features.dim() == 1:
            audio_features = audio_features.unsqueeze(0)  # 确保是二维的
        audio_output = self.audio_classifier(audio_features)

        # 提取文本特征
        if text.dim() != 2:
            text = text.unsqueeze(0)  # 添加批量维度
        if attention_mask.dim() != 2:
            attention_mask = attention_mask.unsqueeze(0)  # 添加批量维度

        text_outputs = self.text_encoder(text, attention_mask=attention_mask)
        text_features = text_outputs.pooler_output  # 形状: [batch_size, feature_dim]
        if text_features.dim() == 1:
            text_features = text_features.unsqueeze(0)  # 确保是二维的
        text_output = self.text_classifier(text_features)

        # 晚期融合：加权平均
        outputs = torch.stack([video_output, audio_output, text_output], dim=0)
        fused_output = torch.sum(outputs * self.fusion_weights.unsqueeze(1).unsqueeze(2), dim=0)

        return fused_output

# 数据预处理
transform_augment = transforms.Compose([
    transforms.RandomResizedCrop((224, 224), scale=(0.8, 1.0)),  # 随机裁剪，增加多样性
    transforms.RandomHorizontalFlip(p=0.5),  # 随机水平翻转
    transforms.RandomRotation(degrees=15),  # 随机旋转 ±15 度
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),  # 随机调整颜色
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 数据加载
csv_file = '../meta.csv'  # 替换为你的CSV文件路径
data = pd.read_csv(csv_file, dtype={'video_id': str, 'clip_id': str, 'annotation': str})

# 划分训练集、验证集和测试集
# 假设划分比例为：训练集 70%，验证集 20%，测试集 10%
train_data, temp_data = train_test_split(data, test_size=0.3, random_state=42)  # 划分出 70% 的训练集
val_data, test_data = train_test_split(temp_data, test_size=1/3, random_state=42)  # 将剩余 30% 划分为验证集和测试集

# 输出各数据集的大小
print('Train data:', len(train_data))
print('Validation data:', len(val_data))
print('Test data:', len(test_data))

# 根据mode列划分数据集
# train_data = data[data["mode"] == "train"]
# val_data = data[data["mode"] == "valid"]
# test_data = data[data["mode"] == "test"]

local_dir = '../Processed'  # 替换为视频帧存储的根目录
# 数据集实例化
train_dataset = MultimodalDataset(train_data, local_dir, transform=transform_augment,augment=True)
val_dataset = MultimodalDataset(val_data, local_dir, transform=transform,augment=False)
test_dataset = MultimodalDataset(test_data, local_dir, transform=transform,augment=False)

# 数据加载器
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

# 模型训练
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('device:', device)
model = MultimodalModel().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-5, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=3, verbose=True,min_lr=1e-7)

# 训练和验证函数
def train(model, dataloader, optimizer, criterion, device):
    model.train()
    running_loss = 0.0
    for batch in dataloader:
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
    correct = 0
    total = 0
    all_labels = []
    all_preds = []
    with torch.no_grad():
        for batch in dataloader:
            video = batch['video'].to(device).float()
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

            # 收集所有标签和预测结果
            all_labels.extend(label.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())

    epoch_loss = running_loss / len(dataloader)
    accuracy = 100 * correct / total  # 准确率（百分比）
    val_f1 = f1_score(all_labels, all_preds, average='weighted')  # 计算加权 F1 指标
    return epoch_loss, accuracy, val_f1

# 测试函数
def test(model, dataloader, device):
    model.eval()
    correct = 0
    total = 0
    all_labels = []
    all_preds = []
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

            # 收集所有标签和预测结果
            all_labels.extend(label.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())

    accuracy = 100 * correct / total
    test_f1 = f1_score(all_labels, all_preds, average='weighted')  # 计算加权 F1 指标
    return accuracy, test_f1

# 定义早停机制的参数
patience = 5  # 允许模型在 5 个轮次内没有改善而不中断训练
delta = 0.001  # 验证集损失改善的最小阈值
best_val_f1 = 0.0 # 初始化最佳验证集损失为无穷大
early_stopping_counter = 0  # 早停计数器
best_model = None

# 主训练循环
num_epochs = 50
training_metrics = []  # 用于存储每轮训练的指标

for epoch in range(num_epochs):
    train_loss = train(model, train_loader, optimizer, criterion, device)
    val_loss, val_acc, val_f1 = validate(model, val_loader, criterion, device)
    scheduler.step(val_loss)
    print(f'Epoch [{epoch + 1}/{num_epochs}] - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val Accuracy: {val_acc:.4f}%, Val F1: {val_f1:.4f}')
    # 输出当前的融合权重
    fusion_weights = model.fusion_weights.detach().cpu().numpy()  # 转换为 NumPy 数组以便打印
    print(f"Fusion Weights: Video={fusion_weights[0]:.4f}, Audio={fusion_weights[1]:.4f}, Text={fusion_weights[2]:.4f}")

    # 将当前轮次的指标存储到列表中
    training_metrics.append({
        'Epoch': epoch + 1,
        'Train Loss': train_loss,
        'Val Loss': val_loss,
        'Val Accuracy': val_acc,
        'Val F1': val_f1,
        'Video Weight': fusion_weights[0],
        'Audio Weight': fusion_weights[1],
        'Text Weight': fusion_weights[2]
    })
    # 早停机制
    if val_f1 > best_val_f1 - delta:
        best_val_f1 = val_f1
        best_model = model
        # 模型保存
        torch.save(model.state_dict(), 'models/resnet+hubert+bert_audio_augment.pth')
        early_stopping_counter = 0  # 重置计数器
    else:
        early_stopping_counter += 1
        print(f"Early stopping counter: {early_stopping_counter}/{patience}")
        if early_stopping_counter >= patience:
            print("Early stopping triggered. Stopping training.")
            break

# 测试模型
test_accuracy, test_f1 = test(best_model, test_loader, device)
print(f'Test Accuracy: {test_accuracy:.2f}%, Test F1: {test_f1:.4f}')

# 将测试集指标添加到训练指标列表中
training_metrics.append({
    'Epoch': 'Test',
    'Train Loss': None,
    'Val Loss': None,
    'Val Accuracy': None,
    'Val F1': None,
    'Video Weight': None,
    'Audio Weight': None,
    'Text Weight': None,
    'Test Accuracy': test_accuracy,
    'Test F1': test_f1
})

# 将训练指标保存为 CSV 文件
metrics_df = pd.DataFrame(training_metrics)
metrics_df.to_csv('./results/resnet+hubert+bert_audio_augment.csv', index=False)
print("Training metrics saved to 'training_metrics.csv'")

# 模型保存
torch.save(model.state_dict(), 'resnet+hubert+bert_audio_augment.pth')