#!/usr/bin/env python3
"""
多模态训练框架使用示例

此脚本展示了如何使用训练框架的各种功能
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config_module import get_config
from data_module import create_data_loaders
from model_module import create_model
from training_module import ModelTrainer


def example_basic_training():
    """基础训练示例"""
    print("=== 基础训练示例 ===")

    # 获取配置
    config = get_config('baseline')

    # 修改一些参数
    config.update({
        'batch_size': 4,  # 小批量用于演示
        'max_epochs': 2,  # 只训练2轮用于演示
    })

    # 创建数据加载器
    train_loader, val_loader, test_loader = create_data_loaders(config)

    # 创建模型
    model = create_model(config)

    # 创建训练器并训练
    trainer = ModelTrainer(config)
    # trainer.train(model, train_loader, val_loader)  # 取消注释以运行训练

    print("基础训练示例完成")


def example_custom_config():
    """自定义配置示例"""
    print("=== 自定义配置示例 ===")

    # 使用自定义配置
    config = get_config(
        'baseline',
        # 自定义参数
        visual_model={'name': 'eva_clip', 'freeze': True},
        audio_model={'name': 'hubert', 'freeze': True},
        fusion_method='attention',
        batch_size=8,
        experiment_name='custom_example'
    )

    print(f"实验名称: {config['experiment_name']}")
    print(f"视觉模型: {config['visual_model']['name']}")
    print(f"音频模型: {config['audio_model']['name']}")
    print(f"融合方法: {config['fusion_method']}")

    print("自定义配置示例完成")


def example_multitask():
    """多任务学习示例"""
    print("=== 多任务学习示例 ===")

    config = get_config('multitask')
    config.update({
        'batch_size': 4,
        'max_epochs': 2,
    })

    print(f"任务类型: {config['task']}")
    print(f"分类权重: {config['classification_weight']}")
    print(f"回归权重: {config['regression_weight']}")

    print("多任务学习示例完成")


def example_different_models():
    """不同模型组合示例"""
    print("=== 不同模型组合示例 ===")

    model_combinations = [
        ('clip', 'whisper', 'bert'),
        ('eva_clip', 'hubert', 'roberta'),
        ('open_clip', 'wav2vec2', 'electra')
    ]

    for visual, audio, text in model_combinations:
        config = get_config(
            visual_model={'name': visual, 'freeze': True},
            audio_model={'name': audio, 'freeze': True},
            text_model={'name': text, 'freeze': True},
            batch_size=4,
            max_epochs=1  # 只创建模型，不训练
        )

        print(f"组合: {visual} + {audio} + {text}")

        # 创建模型验证配置有效性
        try:
            model = create_model(config)
            print("  ✓ 模型创建成功")
        except Exception as e:
            print(f"  ✗ 模型创建失败: {e}")

    print("不同模型组合示例完成")


if __name__ == '__main__':
    print("多模态训练框架使用示例")
    print("=" * 50)

    # 运行示例
    example_basic_training()
    print()

    example_custom_config()
    print()

    example_multitask()
    print()

    example_different_models()
    print()

    print("所有示例运行完成！")
    print("要开始实际训练，请运行: python train.py --config baseline")
