#!/usr/bin/env python3
"""
多模态情感分析训练脚本

支持的功能：
- 三模态（视觉、音频、文本）情感分类
- 灵活的预训练模型切换
- 多种融合策略
- 全面的数据增强
- 多任务学习（分类+回归）
- 命令行参数配置

使用示例：
python train.py --config baseline
python train.py --config multitask --batch_size 16
python train.py --visual_model eva_clip --audio_model hubert --text_model roberta
"""

import argparse
import os
import sys
import torch
import json
from pathlib import Path

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config_module import get_config, save_experiment_config, PREDEFINED_CONFIGS
from data_module import create_data_loaders
from model_module import create_model
from training_module import ModelTrainer


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='多模态情感分析训练脚本')

    # 配置文件相关
    parser.add_argument('--config', type=str, default='baseline',
                       choices=list(PREDEFINED_CONFIGS.keys()) + ['custom'],
                       help='预定义配置名称')
    parser.add_argument('--config_file', type=str, default=None,
                       help='自定义配置文件路径')

    # 模型相关参数
    parser.add_argument('--task', type=str, default=None,
                       choices=['classification', 'regression', 'multitask'],
                       help='任务类型')
    parser.add_argument('--visual_model', type=str, default=None,
                       choices=['clip', 'open_clip', 'eva_clip'],
                       help='视觉模型')
    parser.add_argument('--audio_model', type=str, default=None,
                       choices=['whisper', 'hubert', 'wav2vec2'],
                       help='音频模型')
    parser.add_argument('--text_model', type=str, default=None,
                       choices=['bert', 'roberta', 'electra'],
                       help='文本模型')
    parser.add_argument('--fusion_method', type=str, default=None,
                       choices=['weighted_sum', 'attention', 'concat'],
                       help='融合方法')

    # 训练相关参数
    parser.add_argument('--batch_size', type=int, default=None,
                       help='批次大小')
    parser.add_argument('--max_epochs', type=int, default=None,
                       help='最大训练轮数')
    parser.add_argument('--patience', type=int, default=None,
                       help='早停耐心值')
    parser.add_argument('--save_dir', type=str, default=None,
                       help='模型保存目录')

    # 数据增强相关参数
    parser.add_argument('--visual_augment', action='store_true', default=None,
                       help='启用视觉数据增强')
    parser.add_argument('--no_visual_augment', action='store_true',
                       help='禁用视觉数据增强')
    parser.add_argument('--audio_augment', action='store_true', default=None,
                       help='启用音频数据增强')
    parser.add_argument('--no_audio_augment', action='store_true',
                       help='禁用音频数据增强')

    # 实验相关参数
    parser.add_argument('--experiment_name', type=str, default=None,
                       help='实验名称')
    parser.add_argument('--seed', type=int, default=None,
                       help='随机种子')
    parser.add_argument('--test_only', action='store_true',
                       help='仅进行测试')
    parser.add_argument('--resume', type=str, default=None,
                       help='恢复训练的模型路径')

    # 其他参数
    parser.add_argument('--verbose', action='store_true',
                       help='详细输出')

    return parser.parse_args()


def setup_experiment_dir(config):
    """设置实验目录"""
    experiment_name = config.get('experiment_name', 'experiment')
    base_dir = config.get('save_dir', 'checkpoints')

    # 创建实验目录
    experiment_dir = os.path.join(base_dir, experiment_name)
    os.makedirs(experiment_dir, exist_ok=True)

    # 如果目录已存在，添加时间戳避免覆盖
    if os.listdir(experiment_dir):
        from datetime import datetime
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        experiment_dir = os.path.join(base_dir, f'{experiment_name}_{timestamp}')
        os.makedirs(experiment_dir, exist_ok=True)

    return experiment_dir


def override_config_with_args(config, args):
    """使用命令行参数覆盖配置"""
    # 模型相关
    if args.task:
        config['task'] = args.task
    if args.visual_model:
        config['visual_model']['name'] = args.visual_model
    if args.audio_model:
        config['audio_model']['name'] = args.audio_model
    if args.text_model:
        config['text_model']['name'] = args.text_model
    if args.fusion_method:
        config['fusion_method'] = args.fusion_method

    # 训练相关
    if args.batch_size:
        config['batch_size'] = args.batch_size
    if args.max_epochs:
        config['max_epochs'] = args.max_epochs
    if args.patience:
        config['patience'] = args.patience
    if args.save_dir:
        config['save_dir'] = args.save_dir

    # 数据增强
    if args.visual_augment:
        config['visual_augment'] = True
    if args.no_visual_augment:
        config['visual_augment'] = False
    if args.audio_augment:
        config['audio_augment'] = True
    if args.no_audio_augment:
        config['audio_augment'] = False

    # 实验相关
    if args.experiment_name:
        config['experiment_name'] = args.experiment_name
    if args.seed:
        config['random_seed'] = args.seed

    return config


def print_experiment_info(config, experiment_dir):
    """打印实验信息"""
    print("=" * 60)
    print("多模态情感分析训练实验")
    print("=" * 60)
    print(f"实验名称: {config['experiment_name']}")
    print(f"实验目录: {experiment_dir}")
    print(f"任务类型: {config['task']}")
    print(f"视觉模型: {config['visual_model']['name']}")
    print(f"音频模型: {config['audio_model']['name']}")
    print(f"文本模型: {config['text_model']['name']}")
    print(f"融合方法: {config['fusion_method']}")
    print(f"批次大小: {config['batch_size']}")
    print(f"最大轮数: {config['max_epochs']}")
    print(f"设备: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    print("-" * 60)


def main():
    """主函数"""
    args = parse_args()

    # 获取基础配置
    if args.config == 'custom' and args.config_file:
        config = get_config(config_file=args.config_file)
    else:
        config = get_config(args.config)

    # 使用命令行参数覆盖配置
    config = override_config_with_args(config, args)

    # 设置随机种子
    seed = config.get('random_seed', 42)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # 设置实验目录
    experiment_dir = setup_experiment_dir(config)
    config['experiment_dir'] = experiment_dir

    # 保存实验配置
    save_experiment_config(config, experiment_dir)

    # 打印实验信息
    print_experiment_info(config, experiment_dir)

    try:
        # 创建数据加载器
        print("正在创建数据加载器...")
        train_loader, val_loader, test_loader = create_data_loaders(config)

        # 创建模型
        print("正在创建模型...")
        model = create_model(config)

        # 创建训练器
        trainer = ModelTrainer(config)

        if args.test_only:
            # 仅测试模式
            if args.resume:
                print(f"正在加载模型: {args.resume}")
                trainer.load_model(model, args.resume)

            print("正在进行测试...")
            test_results = trainer.test(model, test_loader, trainer.device)

            # 保存测试结果
            results_file = os.path.join(experiment_dir, 'test_results.json')
            with open(results_file, 'w', encoding='utf-8') as f:
                json.dump(test_results, f, indent=2, ensure_ascii=False)

            print("测试结果:")
            print(".4f")
            print(".4f")
            print("详细分类报告:")
            print(test_results['classification_report'])

        else:
            # 训练模式
            if args.resume:
                print(f"正在恢复训练: {args.resume}")
                trainer.load_model(model, args.resume)

            print("开始训练...")
            best_model_path, history = trainer.train(model, train_loader, val_loader)

            print(f"训练完成！最佳模型保存至: {best_model_path}")

            # 在测试集上评估最佳模型
            print("正在测试最佳模型...")
            trainer.load_model(model, best_model_path)
            test_results = trainer.test(model, test_loader, trainer.device)

            # 保存测试结果
            results_file = os.path.join(experiment_dir, 'test_results.json')
            with open(results_file, 'w', encoding='utf-8') as f:
                json.dump(test_results, f, indent=2, ensure_ascii=False)

            print("最终测试结果:")
            print(".4f")
            print(".4f")

            # 保存完整结果摘要
            summary = {
                'experiment_name': config['experiment_name'],
                'config': config,
                'best_model_path': best_model_path,
                'final_test_accuracy': test_results['accuracy'],
                'final_test_f1': test_results['f1_score'],
                'training_history': history
            }

            summary_file = os.path.join(experiment_dir, 'experiment_summary.json')
            with open(summary_file, 'w', encoding='utf-8') as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)

    except Exception as e:
        print(f"训练过程中出现错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1

    print("实验完成！")
    return 0


if __name__ == '__main__':
    exit(main())
