import os
import random
import librosa
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from transformers import BertTokenizer, AutoTokenizer
import torchaudio
import numpy as np


class MultimodalAugmentation:
    """多模态数据增强类"""

    def __init__(self, config):
        self.config = config

        # 视觉数据增强
        self.visual_transforms = self._get_visual_transforms()

        # 音频数据增强
        self.audio_transforms = self._get_audio_transforms()

        # 文本数据增强
        self.text_transforms = self._get_text_transforms()

    def _get_visual_transforms(self):
        """获取视觉数据增强变换"""
        transforms_list = []

        if self.config.get('visual_augment', True):
            transforms_list.extend([
                transforms.RandomResizedCrop(
                    (224, 224),
                    scale=(0.8, 1.0)
                ),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(
                    brightness=0.2,
                    contrast=0.2,
                    saturation=0.2,
                    hue=0.1
                ),
            ])

        transforms_list.extend([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        return transforms.Compose(transforms_list)

    def _get_audio_transforms(self):
        """获取音频数据增强变换"""
        return {
            'noise_injection': self.config.get('audio_noise_injection', 0.0),
            'pitch_shift': self.config.get('audio_pitch_shift', 0.0),
            'time_stretch': self.config.get('audio_time_stretch', 1.0),
            'volume_change': self.config.get('audio_volume_change', 1.0)
        }

    def _get_text_transforms(self):
        """获取文本数据增强变换"""
        return {
            'random_mask': self.config.get('text_random_mask', 0.0),
            'synonym_replace': self.config.get('text_synonym_replace', 0.0)
        }

    def apply_visual_augment(self, image):
        """应用视觉增强"""
        return self.visual_transforms(image)

    def apply_audio_augment(self, audio, sr):
        """应用音频增强"""
        augmented_audio = audio.clone()

        # 添加噪声
        if random.random() < self.audio_transforms['noise_injection']:
            noise = torch.randn_like(augmented_audio) * 0.01
            augmented_audio = augmented_audio + noise

        # 音调变换
        if random.random() < self.audio_transforms['pitch_shift']:
            # 使用torchaudio进行音调变换
            pitch_shift = random.uniform(-2, 2)
            augmented_audio = torchaudio.functional.pitch_shift(
                augmented_audio.unsqueeze(0), sr, pitch_shift
            ).squeeze(0)

        # 时间拉伸
        if random.random() < self.audio_transforms['time_stretch']:
            stretch_rate = random.uniform(0.8, 1.2)
            augmented_audio = torchaudio.functional.time_stretch(
                augmented_audio.unsqueeze(0), sr, stretch_rate
            ).squeeze(0)

        # 音量变化
        if random.random() < self.audio_transforms['volume_change']:
            volume_scale = random.uniform(0.5, 1.5)
            augmented_audio = augmented_audio * volume_scale

        return augmented_audio

    def apply_text_augment(self, text):
        """应用文本增强"""
        # 这里可以实现更复杂的文本增强，如随机遮蔽、同义词替换等
        # 目前先返回原文，后续可以扩展
        return text


class MultimodalDataset(Dataset):
    """多模态数据集类"""

    def __init__(self, data, processed_dir, config, mode='train'):
        self.data = data
        self.processed_dir = processed_dir
        self.config = config
        self.mode = mode

        # 初始化增强器
        self.augmentor = MultimodalAugmentation(config)

        # 初始化tokenizer
        self.tokenizer = self._init_tokenizer()

        # 标签映射
        self.label_mapping = {
            "Positive": 0,
            "Neutral": 1,
            "Negative": 2
        }

        # 数值标签映射（用于回归任务）
        self.numeric_labels = ['label', 'label_T', 'label_A', 'label_V']

    def _init_tokenizer(self):
        """初始化文本tokenizer"""
        tokenizer_name = self.config.get('text_model', 'bert-base-chinese')
        if 'bert' in tokenizer_name.lower():
            return BertTokenizer.from_pretrained(tokenizer_name)
        else:
            return AutoTokenizer.from_pretrained(tokenizer_name)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]

        video_id = str(row['video_id'])
        clip_id = str(row['clip_id']).zfill(4)  # 确保clip_id是4位格式
        text = row['text']
        label = row['annotation']

        # 转换为数值标签
        label_idx = self.label_mapping.get(label, -1)
        if label_idx == -1:
            raise ValueError(f"Unknown label: {label}")

        # 加载视觉数据
        visual_data = self._load_visual_data(video_id, clip_id)

        # 加载音频数据
        audio_data = self._load_audio_data(video_id, clip_id)

        # 处理文本数据
        text_data = self._process_text_data(text)

        # 获取数值标签（用于多任务学习）
        numeric_labels = {}
        for label_name in self.numeric_labels:
            numeric_labels[label_name] = torch.tensor(
                row[label_name], dtype=torch.float32
            )

        return {
            'video': visual_data,
            'audio': audio_data,
            'text_input_ids': text_data['input_ids'],
            'text_attention_mask': text_data['attention_mask'],
            'label': torch.tensor(label_idx, dtype=torch.long),
            'numeric_labels': numeric_labels,
            'video_id': video_id,
            'clip_id': clip_id
        }

    def _load_visual_data(self, video_id, clip_id):
        """加载视觉数据"""
        frame_dir = os.path.join(self.processed_dir, video_id, clip_id, 'frames')

        if not os.path.exists(frame_dir):
            # 如果clip_id没有前导零，尝试不加前导零的版本
            frame_dir = os.path.join(self.processed_dir, video_id, str(int(clip_id)), 'frames')

        if not os.path.exists(frame_dir):
            raise FileNotFoundError(f"Frame directory not found: {frame_dir}")

        frame_files = [f for f in os.listdir(frame_dir) if f.endswith('.jpg')]
        if not frame_files:
            raise FileNotFoundError(f"No frame files found in: {frame_dir}")

        # 随机选择一帧或平均多帧
        if self.config.get('visual_frames', 'single') == 'single':
            frame_file = random.choice(frame_files)
            frame_path = os.path.join(frame_dir, frame_file)
            frame = Image.open(frame_path).convert('RGB')

            # 应用增强
            if self.mode == 'train' and self.config.get('visual_augment', True):
                frame = self.augmentor.apply_visual_augment(frame)
            else:
                # 测试时使用标准预处理
                frame = self.augmentor.visual_transforms.transforms[-3:](frame)  # 只用后三个变换
        else:
            # 多帧平均（可以扩展）
            frame_file = random.choice(frame_files)
            frame_path = os.path.join(frame_dir, frame_file)
            frame = Image.open(frame_path).convert('RGB')
            frame = self.augmentor.apply_visual_augment(frame)

        return frame

    def _load_audio_data(self, video_id, clip_id):
        """加载音频数据"""
        audio_path = os.path.join(self.processed_dir, video_id, clip_id, 'audio', 'audio.wav')

        if not os.path.exists(audio_path):
            # 如果clip_id没有前导零，尝试不加前导零的版本
            audio_path = os.path.join(self.processed_dir, video_id, str(int(clip_id)), 'audio', 'audio.wav')

        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        # 加载音频
        audio, sr = librosa.load(audio_path, sr=self.config.get('audio_sr', 16000))
        audio = torch.tensor(audio, dtype=torch.float32)

        # 应用音频增强
        if self.mode == 'train' and self.config.get('audio_augment', True):
            audio = self.augmentor.apply_audio_augment(audio, sr)

        # 固定长度
        max_length = self.config.get('audio_max_length', 480000)
        if len(audio) > max_length:
            audio = audio[:max_length]
        elif len(audio) < max_length:
            padding = torch.zeros(max_length - len(audio))
            audio = torch.cat((audio, padding))

        return audio

    def _process_text_data(self, text):
        """处理文本数据"""
        # 应用文本增强
        if self.mode == 'train' and self.config.get('text_augment', True):
            text = self.augmentor.apply_text_augment(text)

        # 文本编码
        inputs = self.tokenizer(
            text,
            return_tensors='pt',
            max_length=self.config.get('text_max_length', 128),
            truncation=True,
            padding='max_length'
        )

        return {
            'input_ids': inputs['input_ids'].squeeze(0),
            'attention_mask': inputs['attention_mask'].squeeze(0)
        }


def create_data_loaders(config):
    """创建数据加载器"""
    from torch.utils.data import DataLoader

    # 读取数据
    data = pd.read_csv(config['meta_csv_path'], dtype=str)

    # 根据mode列划分数据集
    if config.get('use_predefined_split', True):
        train_data = data[data["mode"] == "train"]
        val_data = data[data["mode"] == "valid"]
        test_data = data[data["mode"] == "test"]
    else:
        from sklearn.model_selection import train_test_split

        # 自定义划分
        train_data, temp_data = train_test_split(
            data,
            test_size=0.3,
            random_state=config.get('random_seed', 42),
            stratify=data['annotation']
        )
        val_data, test_data = train_test_split(
            temp_data,
            test_size=1/3,
            random_state=config.get('random_seed', 42),
            stratify=temp_data['annotation']
        )

    print(f"Train data: {len(train_data)}")
    print(f"Validation data: {len(val_data)}")
    print(f"Test data: {len(test_data)}")

    # 创建数据集
    train_dataset = MultimodalDataset(
        train_data, config['processed_dir'], config, mode='train'
    )
    val_dataset = MultimodalDataset(
        val_data, config['processed_dir'], config, mode='val'
    )
    test_dataset = MultimodalDataset(
        test_data, config['processed_dir'], config, mode='test'
    )

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.get('batch_size', 8),
        shuffle=True,
        num_workers=config.get('num_workers', 4),
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.get('batch_size', 8),
        shuffle=False,
        num_workers=config.get('num_workers', 4),
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config.get('batch_size', 8),
        shuffle=False,
        num_workers=config.get('num_workers', 4),
        pin_memory=True
    )

    return train_loader, val_loader, test_loader
