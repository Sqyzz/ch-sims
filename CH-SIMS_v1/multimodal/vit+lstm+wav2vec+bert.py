import os

import librosa
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torchaudio
from PIL import Image
from sklearn.metrics import f1_score  # 引入 F1 分数计算函数
from sklearn.model_selection import train_test_split
from timm import create_model
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from transformers import BertTokenizer, BertModel


# 定义数据集类
class MultimodalDataset(Dataset):
    def __init__(self, data, local_dir, transform=None, max_frames=10):
        self.data = data
        self.video_dir = local_dir
        self.audio_dir = local_dir
        self.transform = transform
        self.tokenizer = BertTokenizer.from_pretrained('bert-base-chinese')
        self.max_frames = max_frames  # 最大帧数量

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

        # 标准化帧数量
        if len(frames) > self.max_frames:
            frames = frames[:self.max_frames]  # 截断
        elif len(frames) < self.max_frames:
            # 填充零张量
            padding = torch.zeros(self.max_frames - len(frames), 3, 224, 224)
            frames.extend([padding[i] for i in range(padding.size(0))])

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
    def __init__(self, drop_rate=0.7):
        super(MultimodalModel, self).__init__()
        # 替换为 ViT 模型
        self.video_encoder = create_model('vit_base_patch16_224', pretrained=True)
        self.video_encoder.head = nn.Identity()  # 移除最后的分类头

        # 添加 LSTM 层
        self.video_lstm = nn.LSTM(input_size=self.video_encoder.num_features,
                                  hidden_size=128,
                                  num_layers=1,
                                  batch_first=True,
                                  bidirectional=True)  # 双向 LSTM
        self.video_classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(drop_rate),  # 添加 Dropout
            nn.Linear(128, 3)
        )

        # 音频特征提取器
        bundle = torchaudio.pipelines.WAV2VEC2_BASE
        self.audio_encoder = bundle.get_model()
        self.audio_transform = torchaudio.transforms.Resample(orig_freq=16000, new_freq=16000)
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
            video_features.append(frame_features)

        # 将视频特征列表转换为张量
        video_features = torch.stack(video_features)  # [batch_size, num_frames, features]

        # 通过 LSTM 提取时间序列特征
        lstm_out, _ = self.video_lstm(video_features)  # [batch_size, num_frames, hidden_size * 2]
        lstm_out = lstm_out[:, -1, :]  # 取最后一时间步的输出 [batch_size, hidden_size * 2]
        video_output = self.video_classifier(lstm_out)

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
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 数据加载
csv_file = 'meta.csv'  # 替换为你的CSV文件路径
data = pd.read_csv(csv_file,dtype={'video_id': str, 'clip_id': str, 'annotation': str})

# 打乱数据顺序
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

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
# print('train_data:', len(train_data))
# print('val_data:', len(val_data))
# print('test_data:', len(test_data))

local_dir = 'Processed'  # 替换为视频帧存储的根目录
# 数据集实例化
train_dataset = MultimodalDataset(train_data, local_dir, transform=transform)
val_dataset = MultimodalDataset(val_data, local_dir, transform=transform)
test_dataset = MultimodalDataset(test_data, local_dir, transform=transform)

# 数据加载器
train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, collate_fn=custom_collate_fn)
val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, collate_fn=custom_collate_fn)
test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, collate_fn=custom_collate_fn)

# 模型训练
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = MultimodalModel().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-5, weight_decay=5e-3)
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

# 修改验证函数，增加 F1 分数计算
def validate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_labels = []  # 用于存储所有真实标签
    all_preds = []  # 用于存储所有预测结果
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

            # 收集所有标签和预测结果
            all_labels.extend(label.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())

    epoch_loss = running_loss / len(dataloader)
    accuracy = 100 * correct / total  # 准确率（百分比）
    f1 = f1_score(all_labels, all_preds, average='weighted')  # 计算加权 F1 分数
    return epoch_loss, accuracy, f1

def test(model, dataloader, device):
    model.eval()
    correct = 0
    total = 0
    all_labels = []  # 用于存储所有真实标签
    all_preds = []  # 用于存储所有预测结果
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

            # 收集所有标签和预测结果
            all_labels.extend(label.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())

    accuracy = 100 * correct / total
    f1 = f1_score(all_labels, all_preds, average='weighted')  # 计算加权 F1 分数
    return accuracy, f1

# 主训练循环中增加 F1 分数的输出
num_epochs = 20
for epoch in range(num_epochs):
    train_loss = train(model, train_loader, optimizer, criterion, device)
    val_loss, val_acc, val_f1 = validate(model, val_loader, criterion, device)
    scheduler.step(val_loss)
    print(f'Epoch [{epoch + 1}/{num_epochs}] - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val Accuracy: {val_acc:.4f}%, Val F1 Score: {val_f1:.4f}')
    # 输出当前的融合权重
    fusion_weights = model.fusion_weights.detach().cpu().numpy()  # 转换为 NumPy 数组以便打印
    print(f"Fusion Weights: Video={fusion_weights[0]:.4f}, Audio={fusion_weights[1]:.4f}, Text={fusion_weights[2]:.4f}")

# 测试模型并输出 F1 分数
test_accuracy, test_f1 = test(model, test_loader, device)
print(f'Test Accuracy: {test_accuracy:.2f}%, Test F1 Score: {test_f1:.4f}')

# 模型保存
torch.save(model.state_dict(), 'multimodal_model.pth')