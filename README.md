# CH-SIMS Multimodal Sentiment Analysis

本仓库用于中文多模态情感分析实验，包含两个阶段的实现代码（`CH-SIMS_v1` 与 `ch-simsv2s`），覆盖视觉、音频、文本三模态建模与融合对比。

## 项目现状

- 已整理并上传主要源码、训练脚本、实验工具脚本。
- 数据与大体积资源文件默认不纳入仓库版本管理（见 `.gitignore`）。
- 当前代码以研究实验为主，包含多种模型组合与消融/对比脚本。

## 目录说明

```text
.
├── CH-SIMS_v1/                # 第一版实验代码
├── ch-simsv2s/                # 第二版实验代码（含 test_train 模块化训练框架）
│   ├── test_train/            # 推荐训练入口（配置化）
│   ├── multimodel/            # 多模态融合模型脚本
│   ├── fusion_compare/        # 融合策略对比实验
│   ├── Ablation/              # 消融实验
│   └── tools/                 # 实验辅助工具
├── tools/                     # 通用脚本（绘图、清洗、报告等）
├── run.py                     # 批量运行目录下脚本的入口
└── .gitignore                 # 已忽略 Raw/Processed/models/results/reports 等资源目录
```

## 环境要求

- Python 3.9+
- PyTorch（建议按 CUDA 版本安装）
- 主要依赖：`transformers`、`open_clip`、`pandas`、`scikit-learn`、`librosa`、`tqdm`

可参考安装：

```bash
pip install torch torchvision torchaudio
pip install transformers open_clip pandas scikit-learn librosa tqdm
```

## 快速开始

推荐从 `ch-simsv2s/test_train` 开始：

```bash
cd ch-simsv2s/test_train
python train.py --config baseline
```

常用示例：

```bash
python train.py --config multitask
python train.py --visual_model eva_clip --audio_model hubert --text_model roberta
python train.py --config baseline --test_only --resume checkpoints/baseline/best_model.pth
```

## 数据说明

- 训练依赖本地数据目录（如 `Raw/`、`Processed/`）与元数据文件（如 `meta.csv`）。
- 这些资源文件不包含在 Git 仓库中，请在本地按脚本约定路径准备。

## 备注

- 仓库中存在部分历史/探索性脚本（如 `abandoned/`），默认作为实验记录保留。
- 如需统一训练入口，可优先使用 `ch-simsv2s/test_train/train.py`。
