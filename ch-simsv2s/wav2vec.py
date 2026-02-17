import os

import librosa
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torchaudio
from bayes_opt import BayesianOptimization
from sklearn.metrics import classification_report, f1_score, accuracy_score
from sklearn.model_selection import train_test_split, ParameterGrid
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup
from tools.generate_sample_test import oversample_neutral_samples


G_best_f1 = 0
previous_best = 0

# 数据集类
import librosa
import random

class AudioDataset(torch.utils.data.Dataset):
    def __init__(self, data, local_dir, augment=False):
        self.data = data
        self.audio_dir = local_dir
        self.augment = augment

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
        label = self.data.iloc[idx, 7]

        # 将字符串标签映射为整数
        label = self.label_mapping.get(label, -1)  # 如果标签不在映射中，返回 -1
        if label == -1:
            raise ValueError(f"Unknown label: {label}")

        # 音频路径
        audio_path = os.path.join(self.audio_dir, video_id, clip_id, 'audio/audio.wav')
        audio, sr = librosa.load(audio_path, sr=16000)  # 使用16kHz采样率
        audio = torch.tensor(audio, dtype=torch.float32)

        # 如果启用增强
        if  label == 1:
            audio = self.apply_augmentation(audio, sr)

        # 确保音频长度一致
        max_length = 48000  # 定义一个固定长度
        if len(audio) > max_length:
            audio = audio[:max_length]  # 截断
        elif len(audio) < max_length:
            padding = torch.zeros(max_length - len(audio))  # 填充
            audio = torch.cat((audio, padding))

        return {
            'audio': audio,
            'label': torch.tensor(label, dtype=torch.long)
        }

    def apply_augmentation(self, audio, sr):
        # 随机选择一种增强方法
        augmentation_method = random.choice([
            self.add_noise,  # 添加适量噪声
            self.adjust_volume,  # 调整音量
            self.no_augmentation  # 不进行增强
        ])
        return augmentation_method(audio, sr)

    def add_noise(self, audio, sr, noise_factor=0.01):
        noise = torch.randn_like(audio) * noise_factor
        augmented_audio = audio + noise
        return torch.clamp(augmented_audio, -1.0, 1.0)

    def time_stretch(self, audio, sr, rate=0.9):
        audio_np = audio.numpy()  # 转换为 NumPy 数组
        stretched_audio = librosa.effects.time_stretch(audio_np, rate=rate)
        return torch.tensor(stretched_audio, dtype=torch.float32)  # 转换回 PyTorch 张量

    def pitch_shift(self, audio, sr, n_steps=1):
        audio_np = audio.numpy()  # 转换为 NumPy 数组
        shifted_audio = librosa.effects.pitch_shift(audio_np, sr=sr, n_steps=n_steps)
        return torch.tensor(shifted_audio, dtype=torch.float32)  # 转换回 PyTorch 张量

    def adjust_volume(self, audio, sr, factor=0.8):
        return audio * factor

    def reverse_audio(self, audio, sr):
        return torch.flip(audio, [0])

    def no_augmentation(self, audio, sr):
        # 不对音频数据进行任何增强，直接返回原始音频
        return audio

# 模型定义
class EmotionClassifier(nn.Module):
    def __init__(self,drop_rate = 0.0):
        super(EmotionClassifier, self).__init__()
        # 音频特征提取器
        bundle = torchaudio.pipelines.WAV2VEC2_BASE  # 使用预训练模型管道
        self.audio_encoder = bundle.get_model()
        self.audio_transform = torchaudio.transforms.Resample(orig_freq=16000, new_freq=16000)  # 根据需要调整采样率
        self.audio_classifier = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(drop_rate),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(drop_rate),
            nn.Linear(128, 3)
        )

    def forward(self, audio):
        # 提取音频特征
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)  # 确保音频数据是二维的 [batch_size, time]
        audio_outputs = self.audio_encoder(audio)
        audio_features = audio_outputs[0].mean(dim=1)  # 聚合时间维度，形状: [batch_size, feature_dim]
        if audio_features.dim() == 1:
            audio_features = audio_features.unsqueeze(0)  # 确保是二维的
        audio_output = self.audio_classifier(audio_features)
        return audio_output

# 训练和验证函数
def train(model, dataloader, optimizer, criterion, device,scheduler):
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []
    for batch in dataloader:
        audio = batch['audio'].to(device)
        labels = batch['label'].to(device)
        optimizer.zero_grad()
        outputs = model(audio)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        scheduler.step()
        total_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='weighted')
    return total_loss / len(dataloader), accuracy, f1

def validate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in dataloader:
            audio = batch['audio'].to(device)
            labels = batch['label'].to(device)
            outputs = model(audio)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='weighted')
    return total_loss / len(dataloader), accuracy, f1

# 测试函数
def test(model, dataloader, device):
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in dataloader:
            audio = batch['audio'].to(device)
            labels = batch['label'].to(device)
            outputs = model(audio)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='weighted')
    report = classification_report(all_labels, all_preds, target_names=["Positive", "Neutral", "Negative"])
    return accuracy, f1, report

# 数据加载
#data = pd.read_csv('meta.csv')  # 替换为实际的数据文件路径
data = oversample_neutral_samples('./meta.csv')
local_dir = 'Processed'  # 替换为音频数据的本地目录路径

# 划分训练集、验证集和测试集
# 假设划分比例为：训练集 70%，验证集 20%，测试集 10%
train_data, temp_data = train_test_split(data, test_size=0.3, random_state=42,stratify=data.iloc[:,7])  # 划分出 70% 的训练集
val_data, test_data = train_test_split(temp_data, test_size=1/3, random_state=42,stratify=temp_data.iloc[:,7])  # 将剩余 30% 划分为验证集和测试集

# 根据 mode 列区分训练集、验证集和测试集
# train_data = data[data['mode'] == 'train']
# val_data = data[data['mode'] == 'valid']
# test_data = data[data['mode'] == 'test']

train_dataset = AudioDataset(train_data, local_dir,augment=True)
val_dataset = AudioDataset(val_data, local_dir)
test_dataset = AudioDataset(test_data, local_dir)

train_dataloader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_dataloader = DataLoader(val_dataset, batch_size=16, shuffle=False)
test_dataloader = DataLoader(test_dataset, batch_size=16, shuffle=False)

# 定义目标函数
def objective(learning_rate, decay_rate, drop_rate):
    # 初始化模型、优化器和损失函数
    global G_best_f1
    global previous_best
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EmotionClassifier(drop_rate=drop_rate).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=decay_rate)
    criterion = nn.CrossEntropyLoss()

    best_val_f1 = 0.0
    epochs = 30
    patience = 3
    best_epoch = -1
    metrics = []
    num_training_steps = len(train_dataloader) * epochs
    num_warmup_steps = int(num_training_steps * 0.1)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=num_warmup_steps, num_training_steps=num_training_steps)

    for epoch in range(epochs):
        train_loss, train_acc, train_f1 = train(model, train_dataloader, optimizer, criterion, device,scheduler)
        val_loss, val_acc, val_f1 = validate(model, val_dataloader, criterion, device)
        # 保存指标
        metrics.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'train_accuracy': train_acc,
            'train_f1': train_f1,
            'val_loss': val_loss,
            'val_accuracy': val_acc,
            'val_f1': val_f1
        })

        print(f"Epoch {epoch + 1}/{epochs}")
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, Train F1: {train_f1:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            if best_val_f1 > G_best_f1:
                G_best_f1 = best_val_f1
                torch.save(model.state_dict(), './models/wav2vec.pth')
                print('saved best model')
            best_epoch = epoch
        elif epoch - best_epoch >= patience:
            break
        else:
            print(epoch - best_epoch)
        # 将 metrics 保存为 CSV 文件
    if best_val_f1 > previous_best:
        metrics_df = pd.DataFrame(metrics)
        metrics_df.to_csv(f'./results/wav2vec.csv', index=False)
        print('saved csv')

    return best_val_f1

# 定义贝叶斯优化的参数范围
pbounds = {
    'learning_rate': (1e-7, 1e-5),
    'decay_rate': (1e-5, 5e-3),
    'drop_rate': (0.1, 0.5)
}

# 初始化贝叶斯优化器
optimizer = BayesianOptimization(
    f=objective,
    pbounds=pbounds,
    random_state=42,
    verbose=2
)

# 动态停止条件：目标函数值的变化小于阈值
threshold = 1e-4
op_patience = 0
# 开始优化
for i in range(10):  # 最大迭代次数
    optimizer.maximize(
        init_points=8 if i == 0 else 0,  # 第一次迭代随机选择一个初始点，后续迭代不再随机选择
        n_iter=1
    )
    current_best = optimizer._space.target[-1]  # 获取当前最优目标函数值

    if previous_best is not None and (current_best - previous_best) < threshold:
        if op_patience >3:
            print("Stopping optimization based on target value threshold.")
            break
        else:
            op_patience += 1
            print(f'Bayesian patience: {op_patience}')
    else:
        previous_best = current_best
        op_patience = 0
        print('best', current_best)

# 输出最佳参数组合
best_params = optimizer.max['params']
print("Best parameters found:")
print(best_params)

# 测试最优模型
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = EmotionClassifier().to(device)
model.load_state_dict(torch.load('./models/wav2vec.pth'))
test_acc, test_f1, test_report = test(model, test_dataloader, device)
print(f"Test Accuracy: {test_acc:.4f}, Test F1: {test_f1:.4f}")
print("Test Classification Report:")
print(test_report)

import datetime

# 获取当前时间戳
current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
# 将测试报告保存到文本文件
with open('./reports/wav2vec.txt', 'w') as f:
    f.write(f'lr = {best_params["learning_rate"]}\n')
    f.write(f'dropout = {best_params["drop_rate"]}\n')
    f.write(f'decay = {best_params["decay_rate"]}\n')
    f.write(f"Test Accuracy: {test_acc:.4f}\n")
    f.write(f"Test F1: {test_f1:.4f}\n")
    f.write("Test Classification Report:\n")
    f.write(test_report)
    f.write(f"Timestamp: {current_time}\n")