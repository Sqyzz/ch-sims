import json
import os
from pathlib import Path


class ConfigManager:
    """配置管理器"""

    def __init__(self, config_file=None):
        self.config_file = config_file
        self.config = self.get_default_config()

        if config_file and os.path.exists(config_file):
            self.load_config(config_file)

    def get_default_config(self):
        """获取默认配置"""
        return {
            # 数据配置
            'meta_csv_path': '../meta.csv',
            'processed_dir': '../Processed',
            'use_predefined_split': True,
            'random_seed': 42,

            # 模型配置
            'task': 'classification',  # 'classification', 'regression', 'multitask'
            'num_classes': 3,

            # 视觉模型配置
            'visual_model': {
                'name': 'clip',  # 'clip', 'open_clip', 'eva_clip'
                'freeze': True
            },

            # 音频模型配置
            'audio_model': {
                'name': 'whisper',  # 'whisper', 'hubert', 'wav2vec2'
                'freeze': True
            },

            # 文本模型配置
            'text_model': {
                'name': 'bert',  # 'bert', 'roberta', 'electra'
                'freeze': True
            },

            # 融合配置
            'fusion_method': 'weighted_sum',  # 'weighted_sum', 'attention', 'concat'

            # 分类器配置
            'classifier_hidden_dim': 128,
            'visual_dropout': 0.5,
            'audio_dropout': 0.5,
            'text_dropout': 0.5,
            'fusion_dropout': 0.3,

            # 回归器配置（用于多任务学习）
            'regressor_hidden_dim': 256,
            'regressor_dropout': 0.3,

            # 数据增强配置
            'visual_augment': True,
            'audio_augment': True,
            'text_augment': False,

            # 音频增强参数
            'audio_noise_injection': 0.1,
            'audio_pitch_shift': 0.1,
            'audio_time_stretch': 1.0,
            'audio_volume_change': 0.1,

            # 文本增强参数
            'text_random_mask': 0.1,
            'text_synonym_replace': 0.1,

            # 数据处理配置
            'batch_size': 8,
            'num_workers': 4,
            'audio_sr': 16000,
            'audio_max_length': 480000,  # 30秒 at 16kHz
            'text_max_length': 128,
            'visual_frames': 'single',  # 'single' 或 'multi'

            # 训练配置
            'max_epochs': 50,
            'patience': 7,
            'save_dir': 'checkpoints',

            # 多任务学习权重
            'classification_weight': 1.0,
            'regression_weight': 0.5,

            # 优化器配置
            'optimizer': {
                'name': 'adam',
                'visual_lr': 1e-5,
                'audio_lr': 1e-4,
                'text_lr': 1e-5,
                'classifier_lr': 1e-4,
                'fusion_lr': 1e-4,
                'visual_decay': 1e-4,
                'audio_decay': 1e-2,
                'text_decay': 1e-4,
                'classifier_decay': 0.0
            },

            # 学习率调度器配置
            'scheduler': {
                'name': 'plateau',
                'factor': 0.1,
                'patience': 3,
                'min_lr': 1e-8
            },

            # 实验配置
            'experiment_name': 'multimodal_baseline',
            'log_level': 'INFO'
        }

    def load_config(self, config_file):
        """从文件加载配置"""
        with open(config_file, 'r', encoding='utf-8') as f:
            loaded_config = json.load(f)

        # 递归更新配置
        self._update_config(self.config, loaded_config)

    def _update_config(self, base_config, update_config):
        """递归更新配置字典"""
        for key, value in update_config.items():
            if isinstance(value, dict) and key in base_config and isinstance(base_config[key], dict):
                self._update_config(base_config[key], value)
            else:
                base_config[key] = value

    def save_config(self, config_file=None):
        """保存配置到文件"""
        if config_file is None:
            config_file = self.config_file

        if config_file is None:
            timestamp = Path(self.config.get('save_dir', 'checkpoints')).name
            config_file = f'config_{timestamp}.json'

        os.makedirs(os.path.dirname(config_file), exist_ok=True)

        with open(config_file, 'w', encoding='utf-8') as f:
            json.dump(self.config, f, indent=2, ensure_ascii=False)

        print(f"Configuration saved to {config_file}")

    def get_config(self):
        """获取当前配置"""
        return self.config

    def update_config(self, updates):
        """更新配置"""
        self._update_config(self.config, updates)

    def print_config(self):
        """打印当前配置"""
        print("Current Configuration:")
        print(json.dumps(self.config, indent=2, ensure_ascii=False))


# 预定义配置模板
PREDEFINED_CONFIGS = {
    'baseline': {
        'experiment_name': 'baseline_clip_whisper_bert',
        'visual_model': {'name': 'clip', 'freeze': True},
        'audio_model': {'name': 'whisper', 'freeze': True},
        'text_model': {'name': 'bert', 'freeze': True},
        'fusion_method': 'weighted_sum'
    },

    'unimodal_visual': {
        'experiment_name': 'unimodal_visual_only',
        'audio_model': {'name': 'whisper', 'freeze': True},
        'text_model': {'name': 'bert', 'freeze': True},
        'fusion_method': 'weighted_sum',
        'visual_augment': True,
        'audio_augment': False,
        'text_augment': False
    },

    'unimodal_audio': {
        'experiment_name': 'unimodal_audio_only',
        'visual_model': {'name': 'clip', 'freeze': True},
        'text_model': {'name': 'bert', 'freeze': True},
        'fusion_method': 'weighted_sum',
        'visual_augment': False,
        'audio_augment': True,
        'text_augment': False
    },

    'unimodal_text': {
        'experiment_name': 'unimodal_text_only',
        'visual_model': {'name': 'clip', 'freeze': True},
        'audio_model': {'name': 'whisper', 'freeze': True},
        'fusion_method': 'weighted_sum',
        'visual_augment': False,
        'audio_augment': False,
        'text_augment': True
    },

    'multitask': {
        'experiment_name': 'multitask_classification_regression',
        'task': 'multitask',
        'fusion_method': 'attention',
        'classification_weight': 1.0,
        'regression_weight': 0.3
    },

    'attention_fusion': {
        'experiment_name': 'attention_fusion',
        'fusion_method': 'attention',
        'visual_augment': True,
        'audio_augment': True,
        'text_augment': False
    },

    'concat_fusion': {
        'experiment_name': 'concat_fusion',
        'fusion_method': 'concat',
        'fusion_dropout': 0.5
    },

    'eva_clip_whisper_bert': {
        'experiment_name': 'eva_clip_whisper_bert',
        'visual_model': {'name': 'eva_clip', 'freeze': True},
        'audio_model': {'name': 'whisper', 'freeze': True},
        'text_model': {'name': 'bert', 'freeze': True},
        'fusion_method': 'weighted_sum'
    },

    'clip_hubert_roberta': {
        'experiment_name': 'clip_hubert_roberta',
        'visual_model': {'name': 'clip', 'freeze': True},
        'audio_model': {'name': 'hubert', 'freeze': True},
        'text_model': {'name': 'roberta', 'freeze': True},
        'fusion_method': 'weighted_sum'
    },

    'finetune_all': {
        'experiment_name': 'finetune_all_encoders',
        'visual_model': {'name': 'clip', 'freeze': False},
        'audio_model': {'name': 'whisper', 'freeze': False},
        'text_model': {'name': 'bert', 'freeze': False},
        'fusion_method': 'attention',
        'optimizer': {
            'visual_lr': 5e-6,
            'audio_lr': 5e-5,
            'text_lr': 5e-6,
            'visual_decay': 1e-4,
            'audio_decay': 1e-2,
            'text_decay': 1e-4
        }
    }
}


def get_config(config_name=None, config_file=None, **kwargs):
    """获取配置的便捷函数"""
    config_manager = ConfigManager(config_file)

    # 如果指定了预定义配置，则应用
    if config_name and config_name in PREDEFINED_CONFIGS:
        config_manager.update_config(PREDEFINED_CONFIGS[config_name])

    # 应用额外的配置更新
    if kwargs:
        config_manager.update_config(kwargs)

    return config_manager.get_config()


def save_experiment_config(config, experiment_dir):
    """保存实验配置"""
    config_file = os.path.join(experiment_dir, 'experiment_config.json')
    os.makedirs(experiment_dir, exist_ok=True)

    with open(config_file, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)


def load_experiment_config(experiment_dir):
    """加载实验配置"""
    config_file = os.path.join(experiment_dir, 'experiment_config.json')
    if os.path.exists(config_file):
        with open(config_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    return None
