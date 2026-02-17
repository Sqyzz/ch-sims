"""
时间序列对齐的多模态融合模型
- 视频：提取多帧特征，保留时间维度 [T_v, C]
- 音频：分段提取特征，保留时间维度 [T_a, C]
- 文本：全局特征 [C]
- 融合：Cross-modal Attention + Temporal Transformer
"""

import os
import random
import librosa
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from sklearn.metrics import f1_score, classification_report
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from transformers import BertTokenizer, BertModel, AutoProcessor, AutoModel

from tools.generate_sample_test import oversample_neutral_samples

torch.backends.cuda.enable_flash_sdp(True)


# ============================================================================
# 数据集类：支持时间序列对齐
# ============================================================================
class TemporalMultimodalDataset(Dataset):
    """
    时间对齐的多模态数据集
    - num_video_frames: 提取的视频帧数
    - num_audio_segments: 音频分段数量
    """
    def __init__(self, data, local_dir, num_video_frames=8, num_audio_segments=8, 
                 transform=None, augment=False):
        self.data = data
        self.video_dir = local_dir
        self.audio_dir = local_dir
        self.transform = transform
        self.tokenizer = BertTokenizer.from_pretrained('bert-base-chinese')
        self.augment = augment
        self.num_video_frames = num_video_frames
        self.num_audio_segments = num_audio_segments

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
        label = self.label_mapping.get(label, -1)
        if label == -1:
            raise ValueError(f"Unknown label: {label}")

        # ==================== 视频处理：提取多帧 ====================
        frame_dir = os.path.join(self.video_dir, video_id, clip_id, 'frames')
        frame_files = sorted(os.listdir(frame_dir))
        
        # 均匀采样 num_video_frames 帧
        if len(frame_files) >= self.num_video_frames:
            indices = np.linspace(0, len(frame_files) - 1, self.num_video_frames, dtype=int)
            selected_frames = [frame_files[i] for i in indices]
        else:
            # 如果帧数不足，则重复采样
            selected_frames = [frame_files[i % len(frame_files)] for i in range(self.num_video_frames)]
        
        # 加载视频帧
        video_frames = []
        for frame_file in selected_frames:
            frame_path = os.path.join(frame_dir, frame_file)
            frame = Image.open(frame_path).convert('RGB')
            if self.transform:
                frame = self.transform(frame)
            video_frames.append(frame)
        
        # 堆叠为 [T, C, H, W]
        video_frames = torch.stack(video_frames, dim=0)

        # ==================== 音频处理：分段提取 ====================
        audio_path = os.path.join(self.audio_dir, video_id, clip_id, 'audio/audio.wav')
        audio, sr = librosa.load(audio_path, sr=16000)
        
        # 计算每段音频的样本数
        samples_per_segment = len(audio) // self.num_audio_segments
        
        # 如果音频太短，则补零
        if samples_per_segment == 0:
            samples_per_segment = 1
            audio = np.pad(audio, (0, self.num_audio_segments - len(audio)), mode='constant')
        
        # 分段提取音频
        audio_segments = []
        for i in range(self.num_audio_segments):
            start = i * samples_per_segment
            end = start + samples_per_segment if i < self.num_audio_segments - 1 else len(audio)
            segment = audio[start:end]
            
            # 确保每段长度一致
            max_segment_length = 480000 // self.num_audio_segments
            if len(segment) > max_segment_length:
                segment = segment[:max_segment_length]
            elif len(segment) < max_segment_length:
                segment = np.pad(segment, (0, max_segment_length - len(segment)), mode='constant')
            
            audio_segments.append(torch.tensor(segment, dtype=torch.float32))
        
        # 堆叠为 [T, L] (T=num_audio_segments, L=segment_length)
        audio_segments = torch.stack(audio_segments, dim=0)

        # ==================== 文本处理 ====================
        inputs = self.tokenizer(text, return_tensors='pt', max_length=128, 
                               truncation=True, padding='max_length')
        input_ids = inputs['input_ids'].squeeze(0)
        attention_mask = inputs['attention_mask'].squeeze(0)

        return {
            'video': video_frames,  # [T_v, C, H, W]
            'audio': audio_segments,  # [T_a, L]
            'text': input_ids,  # [seq_len]
            'attention_mask': attention_mask,  # [seq_len]
            'label': torch.tensor(label, dtype=torch.long)
        }

    def apply_augmentation(self, audio, sr):
        """音频增强"""
        augmentation_method = random.choice([
            self.add_noise,
            self.adjust_volume,
            self.no_augmentation
        ])
        return augmentation_method(audio, sr)

    def add_noise(self, audio, sr, noise_factor=0.01):
        noise = torch.randn_like(audio) * noise_factor
        return torch.clamp(audio + noise, -1.0, 1.0)

    def adjust_volume(self, audio, sr, factor=0.8):
        return audio * factor

    def no_augmentation(self, audio, sr):
        return audio


# ============================================================================
# 时间对齐融合模块
# ============================================================================
class TemporalCrossModalAttention(nn.Module):
    """
    时间对齐的跨模态注意力融合
    实现视频-音频之间的时间同步对齐
    """
    def __init__(self, feature_dim=128, num_heads=8, dropout=0.1):
        super(TemporalCrossModalAttention, self).__init__()
        
        # 视频-音频交叉注意力
        self.video_audio_attention = nn.MultiheadAttention(
            embed_dim=feature_dim, 
            num_heads=num_heads, 
            dropout=dropout,
            batch_first=True
        )
        
        # 音频-视频交叉注意力
        self.audio_video_attention = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # 层归一化
        self.ln1 = nn.LayerNorm(feature_dim)
        self.ln2 = nn.LayerNorm(feature_dim)
        
        # 时间融合的前馈网络
        self.mlp = nn.Sequential(
            nn.Linear(feature_dim * 2, feature_dim * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(feature_dim * 4, feature_dim)
        )
        self.ln3 = nn.LayerNorm(feature_dim)

    def forward(self, video_features, audio_features):
        """
        Args:
            video_features: [B, T_v, C] 视频特征序列
            audio_features: [B, T_a, C] 音频特征序列
        Returns:
            aligned_features: [B, T, C] 对齐后的特征
        """
        # 视频注意力到音频
        video_attended, _ = self.video_audio_attention(
            video_features, audio_features, audio_features
        )
        video_attended = self.ln1(video_features + video_attended)
        
        # 音频注意力到视频
        audio_attended, _ = self.audio_video_attention(
            audio_features, video_features, video_features
        )
        audio_attended = self.ln2(audio_features + audio_attended)
        
        # 时间维度对齐：取平均长度
        T = max(video_attended.size(1), audio_attended.size(1))
        
        # 如果长度不同，使用插值
        if video_attended.size(1) != T:
            video_attended = torch.nn.functional.interpolate(
                video_attended.transpose(1, 2), size=T, mode='linear', align_corners=False
            ).transpose(1, 2)
        
        if audio_attended.size(1) != T:
            audio_attended = torch.nn.functional.interpolate(
                audio_attended.transpose(1, 2), size=T, mode='linear', align_corners=False
            ).transpose(1, 2)
        
        # 融合视频和音频特征
        fused = torch.cat([video_attended, audio_attended], dim=-1)  # [B, T, 2C]
        fused = self.mlp(fused)  # [B, T, C]
        fused = self.ln3(fused)
        
        return fused  # [B, T, C]


class TemporalTransformerFusion(nn.Module):
    """
    时间Transformer融合模块
    用于融合具有时间维度的多模态特征
    """
    def __init__(self, feature_dim=128, num_heads=8, num_layers=2, dropout=0.1):
        super(TemporalTransformerFusion, self).__init__()
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feature_dim,
            nhead=num_heads,
            dim_feedforward=feature_dim * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.global_pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x):
        """
        Args:
            x: [B, T, C] 特征序列
        Returns:
            pooled: [B, C] 全局特征
        """
        # Transformer编码
        x = self.transformer(x)  # [B, T, C]
        
        # 全局时间池化
        x = x.transpose(1, 2)  # [B, C, T]
        x = self.global_pool(x)  # [B, C, 1]
        x = x.squeeze(-1)  # [B, C]
        
        return x


# ============================================================================
# 多模态模型：支持时间对齐
# ============================================================================
class TemporalMultimodalModel(nn.Module):
    """
    时间对齐的多模态融合模型
    
    特征提取：
    - 视频: EVA-02 → 时间特征序列 [T_v, 768]
    - 音频: Whisper → 时间特征序列 [T_a, 512]
    - 文本: BERT → 全局特征 [768]
    
    融合：
    1. 每个模态通过特征投影变为 [T, 128]
    2. 视频-音频交叉注意力对齐
    3. Transformer编码融合
    4. 分类
    """
    def __init__(self,
                 video_model_path=None,
                 whisper_model_path=None,
                 whisper_processor_path=None,
                 bert_model_path=None,
                 video_weights_path=None,
                 whisper_weights_path=None,
                 bert_weights_path=None,
                 num_video_frames=8,
                 num_audio_segments=8,
                 feature_dim=128):
        super(TemporalMultimodalModel, self).__init__()
        
        self.num_video_frames = num_video_frames
        self.num_audio_segments = num_audio_segments
        self.feature_dim = feature_dim

        # ==================== 视频编码器 ====================
        self.eva02 = timm.create_model('eva02_base_patch14_224.mim_in22k', pretrained=True)
        self.eva02.head = nn.Identity()  # 移除分类头
        
        # 视频特征投影到 [T, feature_dim]
        self.video_feature_proj = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, feature_dim)
        )

        # ==================== 音频编码器 ====================
        self.processor = AutoProcessor.from_pretrained(
            whisper_processor_path if whisper_processor_path else "openai/whisper-base"
        )
        self.audio_encoder = AutoModel.from_pretrained(
            whisper_model_path if whisper_model_path else "openai/whisper-base"
        ).encoder
        
        # 音频特征投影到 [T, feature_dim]
        self.audio_feature_proj = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, feature_dim)
        )

        # ==================== 文本编码器 ====================
        self.text_encoder = BertModel.from_pretrained(
            bert_model_path if bert_model_path else 'bert-base-chinese'
        )
        
        # 文本特征投影
        self.text_feature_proj = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, feature_dim)
        )

        # ==================== 时间对齐融合模块 ====================
        # 视频-音频交叉注意力对齐
        self.cross_modal_attention = TemporalCrossModalAttention(
            feature_dim=feature_dim,
            num_heads=8,
            dropout=0.1
        )
        
        # 时间Transformer融合
        self.temporal_fusion = TemporalTransformerFusion(
            feature_dim=feature_dim,
            num_heads=8,
            num_layers=2,
            dropout=0.1
        )
        
        # 文本特征融合
        self.text_fusion_mlp = nn.Sequential(
            nn.Linear(feature_dim * 2, feature_dim * 4),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(feature_dim * 4, feature_dim)
        )

        # ==================== 最终分类器 ====================
        self.final_classifier = nn.Linear(feature_dim, 3)

        # 加载预训练权重
        if video_weights_path:
            eva02_state_dict = torch.load(video_weights_path, map_location=torch.device('cuda'))
            eva02_state_dict = {k.replace('eva02.', ''): v for k, v in eva02_state_dict.items() 
                               if k.startswith('eva02.')}
            self.eva02.load_state_dict(eva02_state_dict, strict=False)
        
        if whisper_weights_path:
            self.audio_encoder.load_state_dict(
                torch.load(whisper_weights_path, map_location=torch.device('cuda')), 
                strict=False
            )
        
        if bert_weights_path:
            self.text_encoder.load_state_dict(
                torch.load(bert_weights_path, map_location=torch.device('cuda')), 
                strict=False
            )

    def forward(self, video, audio, text, attention_mask):
        """
        Args:
            video: [B, T_v, C, H, W] 视频帧序列
            audio: [B, T_a, L] 音频段序列
            text: [B, seq_len] 文本tokens
            attention_mask: [B, seq_len] 文本mask
        Returns:
            output: [B, 3] 分类logits
        """
        B = video.size(0)
        
        # ==================== 提取视频特征 ====================
        # 视频: [B, T_v, C, H, W] → [B*T_v, C, H, W] → [B*T_v, 768] → [B, T_v, feature_dim]
        video_seq = video.reshape(B * self.num_video_frames, *video.shape[2:])
        video_features = self.eva02(video_seq)  # [B*T_v, 768]
        video_features = self.video_feature_proj(video_features)  # [B*T_v, feature_dim]
        video_features = video_features.reshape(B, self.num_video_frames, self.feature_dim)

        # ==================== 提取音频特征 ====================
        # 音频: [B, T_a, L] → [B*T_a, L] → 提取特征 → [B*T_a, 512] → [B, T_a, feature_dim]
        audio_seq = audio.reshape(B * self.num_audio_segments, audio.shape[-1])
        
        # 处理音频
        audio_inputs = self.processor(
            audio_seq.cpu().numpy(), 
            sampling_rate=16000,
            return_tensors="pt",
            padding=True
        )
        audio_inputs = {k: v.to(audio.device) for k, v in audio_inputs.items()}
        audio_outputs = self.audio_encoder(**audio_inputs)
        audio_features_seq = audio_outputs.last_hidden_state  # [B*T_a, seq_len, 512]
        audio_features_seq = audio_features_seq.mean(dim=1)  # [B*T_a, 512] 时间平均池化
        
        audio_features = self.audio_feature_proj(audio_features_seq)  # [B*T_a, feature_dim]
        audio_features = audio_features.reshape(B, self.num_audio_segments, self.feature_dim)

        # ==================== 提取文本特征 ====================
        # 文本: [B, seq_len] → [B, 768] → [B, feature_dim]
        text_outputs = self.text_encoder(text, attention_mask=attention_mask)
        text_features = text_outputs.pooler_output  # [B, 768]
        text_features = self.text_feature_proj(text_features)  # [B, feature_dim]

        # ==================== 时间对齐融合 ====================
        # 视频-音频交叉注意力对齐
        aligned_features = self.cross_modal_attention(video_features, audio_features)
        # aligned_features: [B, T, feature_dim]
        
        # 时间Transformer融合
        fused_va_features = self.temporal_fusion(aligned_features)  # [B, feature_dim]
        
        # 融合文本特征
        combined_features = torch.cat([fused_va_features, text_features], dim=1)  # [B, 2*feature_dim]
        final_features = self.text_fusion_mlp(combined_features)  # [B, feature_dim]

        # ==================== 分类 ====================
        output = self.final_classifier(final_features)  # [B, 3]
        
        return output


# ============================================================================
# 训练和评估
# ============================================================================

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
data = oversample_neutral_samples('../meta.csv')

# 划分数据集
train_data, temp_data = train_test_split(
    data, test_size=0.3, random_state=42, stratify=data.iloc[:, 7]
)
val_data, test_data = train_test_split(
    temp_data, test_size=1/3, random_state=42, stratify=temp_data.iloc[:, 7]
)

print('Train data:', len(train_data))
print('Validation data:', len(val_data))
print('Test data:', len(test_data))

local_dir = '../Processed'

# 时间参数
NUM_VIDEO_FRAMES = 8
NUM_AUDIO_SEGMENTS = 8

# 数据集实例化
train_dataset = TemporalMultimodalDataset(
    train_data, local_dir, 
    num_video_frames=NUM_VIDEO_FRAMES,
    num_audio_segments=NUM_AUDIO_SEGMENTS,
    transform=transform_augment
)
val_dataset = TemporalMultimodalDataset(
    val_data, local_dir,
    num_video_frames=NUM_VIDEO_FRAMES,
    num_audio_segments=NUM_AUDIO_SEGMENTS,
    transform=transform
)
test_dataset = TemporalMultimodalDataset(
    test_data, local_dir,
    num_video_frames=NUM_VIDEO_FRAMES,
    num_audio_segments=NUM_AUDIO_SEGMENTS,
    transform=transform
)

# 数据加载器
train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)

# 模型初始化
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Device:', device)

model = TemporalMultimodalModel(
    video_weights_path='../models/eva_02_base.pth',
    whisper_weights_path='../models/whisper.pth',
    bert_weights_path='../models/bert.pth',
    num_video_frames=NUM_VIDEO_FRAMES,
    num_audio_segments=NUM_AUDIO_SEGMENTS,
    feature_dim=128
).to(device)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam([
    {'params': model.eva02.parameters(), 'lr': 1e-6, 'weight_decay': 1e-3},
    {'params': model.audio_encoder.parameters(), 'lr': 1e-5, 'weight_decay': 4e-3},
    {'params': model.text_encoder.parameters(), 'lr': 1e-5, 'weight_decay': 4e-3},
    {'params': model.cross_modal_attention.parameters(), 'lr': 1e-4, 'weight_decay': 0},
    {'params': model.temporal_fusion.parameters(), 'lr': 1e-4, 'weight_decay': 0},
    {'params': model.text_fusion_mlp.parameters(), 'lr': 1e-4, 'weight_decay': 0},
    {'params': model.final_classifier.parameters(), 'lr': 1e-4, 'weight_decay': 0},
])

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.1, patience=3, min_lr=5e-8
)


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
    
    return running_loss / len(dataloader)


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

            _, predicted = torch.max(outputs, 1)
            total += label.size(0)
            correct += (predicted == label).sum().item()

            all_labels.extend(label.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())

    epoch_loss = running_loss / len(dataloader)
    accuracy = 100 * correct / total
    val_f1 = f1_score(all_labels, all_preds, average='weighted')
    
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

            all_labels.extend(label.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())

    accuracy = 100 * correct / total
    test_f1 = f1_score(all_labels, all_preds, average='weighted')
    report = classification_report(all_labels, all_preds, 
                                   target_names=["Positive", "Neutral", "Negative"])
    
    return accuracy, test_f1, report


# 训练循环
num_epochs = 50
patience = 5
best_val_f1 = 0.0
early_stopping_counter = 0
best_model = None
training_metrics = []

print("\n" + "="*60)
print("开始训练时间对齐多模态模型")
print("="*60 + "\n")

for epoch in range(num_epochs):
    train_loss = train(model, train_loader, optimizer, criterion, device)
    val_loss, val_acc, val_f1 = validate(model, val_loader, criterion, device)
    scheduler.step(val_loss)
    
    print(f'Epoch [{epoch + 1}/{num_epochs}]')
    print(f'  Train Loss: {train_loss:.4f}')
    print(f'  Val Loss: {val_loss:.4f}, Val Accuracy: {val_acc:.2f}%, Val F1: {val_f1:.4f}')
    print(f'  Learning Rate: {scheduler.get_last_lr()}')

    training_metrics.append({
        'Epoch': epoch + 1,
        'Train Loss': train_loss,
        'Val Loss': val_loss,
        'Val Accuracy': val_acc,
        'Val F1': val_f1,
    })

    if val_f1 > best_val_f1:
        best_val_f1 = val_f1
        best_model = model
        torch.save(model.state_dict(), '../models/eva_temporal_alignment.pth')
        early_stopping_counter = 0
        print(f'  ✓ 保存最佳模型')
    else:
        early_stopping_counter += 1
        if early_stopping_counter >= patience:
            print(f"\n早停触发（{patience}个epoch未改善）")
            break

# 测试
print("\n" + "="*60)
print("评估最佳模型")
print("="*60 + "\n")

test_accuracy, test_f1, report = test(best_model, test_loader, device)
print(f'Test Accuracy: {test_accuracy:.2f}%')
print(f'Test F1: {test_f1:.4f}')
print("\nClassification Report:")
print(report)

# 保存结果
training_metrics.append({
    'Epoch': 'Test',
    'Train Loss': None,
    'Val Loss': None,
    'Val Accuracy': None,
    'Val F1': None,
    'Test Accuracy': test_accuracy,
    'Test F1': test_f1
})

metrics_df = pd.DataFrame(training_metrics)
metrics_df.to_csv('../results/eva_temporal_alignment.csv', index=False)
print("\n✓ 训练指标已保存到: ../results/eva_temporal_alignment.csv")

with open('../reports/eva_temporal_alignment.txt', 'w') as f:
    f.write(f"时间对齐多模态融合模型\n")
    f.write(f"{'='*60}\n")
    f.write(f"模型配置:\n")
    f.write(f"  - 视频帧数: {NUM_VIDEO_FRAMES}\n")
    f.write(f"  - 音频分段数: {NUM_AUDIO_SEGMENTS}\n")
    f.write(f"  - 特征维度: 128\n\n")
    f.write(f"Test Accuracy: {test_accuracy:.4f}\n")
    f.write(f"Test F1: {test_f1:.4f}\n\n")
    f.write(f"Classification Report:\n")
    f.write(report)

print("✓ 测试报告已保存到: ../reports/eva_temporal_alignment.txt")

