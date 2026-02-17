import os
import random
import librosa
import open_clip
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.optim as optim
import torchaudio
from PIL import Image
from sklearn.metrics import f1_score, classification_report  # 导入 F1 指标计算函数
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from transformers import BertTokenizer, BertModel, CLIPModel, CLIPProcessor, AutoProcessor, AutoModel
from tools.generate_sample_test import oversample_neutral_samples
torch.backends.cuda.enable_flash_sdp(True)


# 定义数据集类
class MultimodalDataset(Dataset):
    def __init__(self, data, local_dir, transform=None, augment=False):
        self.data = data
        self.video_dir = local_dir
        self.audio_dir = local_dir
        self.transform = transform
        self.tokenizer = BertTokenizer.from_pretrained('bert-base-chinese')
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
        text = self.data.iloc[idx, 2]
        label = self.data.iloc[idx, 7]

        # 将字符串标签映射为整数
        label = self.label_mapping.get(label, -1)  # 如果标签不在映射中，返回 -1
        if label == -1:
            raise ValueError(f"Unknown label: {label}")

        # 视频帧路径
        frame_dir = os.path.join(self.video_dir, video_id, clip_id, 'frames')
        frame_files = sorted(os.listdir(frame_dir))[:16]  # 假设每个视频取前 16 帧
        frame_path = os.path.join(frame_dir, random.choice(frame_files))  # 随机选择一帧
        frame = Image.open(frame_path).convert('RGB')

        if self.transform:
            frame = self.transform(frame)

        audio_path = os.path.join(self.audio_dir, video_id, clip_id, 'audio/audio.wav')
        audio, sr = librosa.load(audio_path, sr=16000)  # 使用16kHz采样率
        audio = torch.tensor(audio, dtype=torch.float32)

        # 如果启用增强
        if label == 1:
            audio = self.apply_augmentation(audio, sr)

        # 确保音频长度一致
        max_length = 480000  # 定义一个固定长度
        if len(audio) > max_length:
            audio = audio[:max_length]  # 截断
        elif len(audio) < max_length:
            padding = torch.zeros(max_length - len(audio))  # 填充
            audio = torch.cat((audio, padding))

        # 确保音频数据是一维张量 [time]
        if audio.dim() != 1:
            audio = audio.squeeze()  # 去掉多余的维度

        # 文本处理
        inputs = self.tokenizer(text, return_tensors='pt', max_length=128, truncation=True, padding='max_length')
        input_ids = inputs['input_ids'].squeeze(0)
        attention_mask = inputs['attention_mask'].squeeze(0)

        return {
            'video': frame,
            'audio': audio,
            'text': input_ids,
            'attention_mask': attention_mask,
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

# 定义模型
class MultimodalModel(nn.Module):
    def __init__(self,
                 video_model_path=None,
                 whisper_model_path=None,
                 whisper_processor_path=None,
                 bert_model_path=None,
                 video_weights_path=None,
                 whisper_weights_path=None,
                 bert_weights_path=None):
        super(MultimodalModel, self).__init__()
        # 视频特征提取器：使用 CLIP 的视觉编码器
        self.eva02 = timm.create_model('eva02_base_patch14_224.mim_in22k', pretrained=True)
        self.video_classifier = self.eva02.head
        # 替换最后的全连接层
        self.video_classifier = nn.Sequential(
            nn.Linear(768, 256),  # 根据eva02模型的输出特征维度调整
            nn.ReLU(),
            nn.Dropout(0.6317786707422371),
            nn.Linear(256, 128),
        )

        # 音频特征提取器
        self.processor = AutoProcessor.from_pretrained(whisper_processor_path if whisper_processor_path else "openai/whisper-base")
        self.audio_encoder = AutoModel.from_pretrained(whisper_model_path if whisper_model_path else "openai/whisper-base").encoder
        self.audio_classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.10823379771832098),
            nn.Linear(256, 128)  # 输出维度调整为 128
        )

        # 文本特征提取器
        self.text_encoder = BertModel.from_pretrained(bert_model_path if bert_model_path else 'bert-base-chinese')
        self.text_classifier = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(0.1624074561769746),
            nn.Linear(256, 128)  # 输出维度调整为 128
        )

        # Transformer 融合模块
        # encoder_layer = nn.TransformerEncoderLayer(d_model=128, nhead=8, dim_feedforward=512, dropout=0.3)
        # self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        # 自注意力融合
        self.self_attention = nn.MultiheadAttention(embed_dim=128, num_heads=8, dropout=0.3, batch_first=True)
        self.attn_layernorm = nn.LayerNorm(128)  # 为了保持稳定性

        # 最终分类器
        self.final_classifier = nn.Linear(128, 3)

        # 加载本地权重（如果提供了权重路径）
        if video_weights_path:
            # 加载 eva02 的权重
            eva02_state_dict = torch.load(video_weights_path, map_location=torch.device('cuda'))
            # 筛选出 eva02 部分的权重，并去掉前缀 "eva02."
            eva02_state_dict = {k.replace('eva02.', ''): v for k, v in eva02_state_dict.items() if
                                k.startswith('eva02.')}
            self.eva02.load_state_dict(eva02_state_dict, strict=False)
        if whisper_weights_path:
            self.audio_encoder.load_state_dict(torch.load(whisper_weights_path, map_location=torch.device('cuda')), strict=False)
        if bert_weights_path:
            self.text_encoder.load_state_dict(torch.load(bert_weights_path, map_location=torch.device('cuda')), strict=False)

    def forward(self, video, audio, text, attention_mask):
        # 提取视频特征
        # 提取视频特征
        video_features = self.eva02(video)  # 通过 eva02 提取视频特征
        video_output = self.video_classifier(video_features)  # 通过 video_classifier 进行分类

        # 提取音频特征
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)  # 确保音频数据是二维的 [batch_size, time]
        inputs = self.processor(audio.cpu().numpy(), sampling_rate=16000, return_tensors="pt", padding=True)
        # 将 inputs 的所有张量移动到设备上（CPU 或 GPU）
        inputs = {k: v.to(audio.device) for k, v in inputs.items()}
        outputs = self.audio_encoder(**inputs)
        audio_features = outputs.last_hidden_state.mean(dim=1)
        audio_output = self.audio_classifier(audio_features)

        # 提取文本特征
        if text.dim() != 2:
            text = text.unsqueeze(0)  # 添加批量维度
        if attention_mask.dim() != 2:
            attention_mask = attention_mask.unsqueeze(0)  # 添加批量维度

        text_outputs = self.text_encoder(text, attention_mask=attention_mask)
        text_features = text_outputs.pooler_output  # 形状: [batch_size, feature_dim]
        text_output = self.text_classifier(text_features)

        # 将不同模态的特征拼接成一个序列
        multimodal_features = torch.stack([video_output, audio_output, text_output], dim=1)  # [batch_size, 3, 128]

        # 使用 MultiheadAttention 替代 TransformerEncoder
        attn_output, _ = self.self_attention(multimodal_features, multimodal_features,
                                             multimodal_features)  # [batch_size, 3, 128]
        attn_output = self.attn_layernorm(attn_output + multimodal_features)  # 残差连接 + LN

        # 融合后的特征平均
        fused_output = attn_output.mean(dim=1)  # [batch_size, 128]

        # 最终分类
        final_output = self.final_classifier(fused_output)

        return final_output

# 数据预处理
transform_augment = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 数据加载
#csv_file = '../meta.csv'  # 替换为你的CSV文件路径
#data = pd.read_csv(csv_file, dtype={'video_id': str, 'clip_id': str, 'annotation': str})
data = oversample_neutral_samples('../meta.csv')

# 划分训练集、验证集和测试集
# 假设划分比例为：训练集 70%，验证集 20%，测试集 10%
train_data, temp_data = train_test_split(data, test_size=0.3, random_state=42,stratify=data.iloc[:,7])  # 划分出 70% 的训练集
val_data, test_data = train_test_split(temp_data, test_size=1/3, random_state=42,stratify=temp_data.iloc[:,7])  # 将剩余 30% 划分为验证集和测试集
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
train_dataset = MultimodalDataset(train_data, local_dir, transform=transform_augment)
val_dataset = MultimodalDataset(val_data, local_dir, transform=transform)
test_dataset = MultimodalDataset(test_data, local_dir, transform=transform)

# 数据加载器
train_loader = DataLoader(train_dataset, batch_size=12, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=12, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=12, shuffle=False)
# 模型训练
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('device:', device)
# 指定本地权重文件路径
video_encoder_path = '../models/eva_02_base.pth'  # 替换为你的视频特征提取器权重路径
audio_encoder_path = '../models/whisper.pth'  # 替换为你的音频特征提取器权重路径
text_encoder_path = '../models/bert.pth'  # 替换为你的文本特征提取器权重路径

# 初始化模型
model = MultimodalModel(video_weights_path=video_encoder_path,
                        whisper_weights_path=audio_encoder_path,
                        bert_weights_path=text_encoder_path).to(device)
criterion = nn.CrossEntropyLoss()

video_lr = 1.2577630995372617e-06
video_decay = 0.0015532814120259547
audio_lr = 9.702107536403745e-06
audio_decay = 0.0035432821632022673
text_lr = 7.884126564776513e-06
text_decay = 0.00030334265725654797

optimizer = optim.Adam([
    {'params': model.eva02.parameters(), 'lr': video_lr, 'weight_decay': video_decay},
    {'params': model.audio_encoder.parameters(), 'lr': audio_lr, 'weight_decay': audio_decay},
    {'params': model.text_encoder.parameters(), 'lr': text_lr, 'weight_decay': text_decay},
    {'params': model.video_classifier.parameters(), 'lr': video_lr, 'weight_decay': video_decay},
    {'params': model.audio_classifier.parameters(), 'lr': audio_lr, 'weight_decay': audio_decay},
    {'params': model.text_classifier.parameters(), 'lr': text_lr, 'weight_decay': text_decay},
])

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=3,min_lr=5e-8)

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
    report = classification_report(all_labels, all_preds, target_names=["Positive", "Neutral", "Negative"])
    return accuracy, test_f1, report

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

    # 将当前轮次的指标存储到列表中
    training_metrics.append({
        'Epoch': epoch + 1,
        'Train Loss': train_loss,
        'Val Loss': val_loss,
        'Val Accuracy': val_acc,
        'Val F1': val_f1,
    })
    # 早停机制
    if val_f1 > best_val_f1 - delta:
        best_val_f1 = val_f1
        best_model = model
        # 模型保存
        torch.save(model.state_dict(), '../models/eva_eva02+whisper+bert_self.pth')
        early_stopping_counter = 0  # 重置计数器
    else:
        early_stopping_counter += 1
        print(f"Early stopping counter: {early_stopping_counter}/{patience}")
        if early_stopping_counter >= patience:
            print("Early stopping triggered. Stopping training.")
            break

# 测试模型
test_accuracy, test_f1,report = test(best_model, test_loader, device)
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
metrics_df.to_csv('../results/eva_clip+whisper+bert_self.csv', index=False)
print("Training metrics saved to 'training_metrics.csv'")

# 将测试报告保存到文本文件
with open('../reports/eva_clip+whisper+bert_self.txt', 'w') as f:
    f.write(f"Test Accuracy: {test_accuracy:.4f}\n")
    f.write(f"Test F1: {test_f1:.4f}\n")
    f.write("Test Classification Report:\n")
    f.write(report)