# 多模态情感分析训练框架

这是一个模块化的多模态情感分析训练框架，支持灵活的预训练模型切换、多种数据增强策略和不同的融合方法。

## 特性

- **三模态支持**: 视觉（图像）、音频（语音）、文本（对话）
- **灵活的预训练模型**: 支持CLIP、EVA-CLIP、Whisper、HuBERT、BERT等多种预训练模型
- **多种融合策略**: 加权求和、注意力融合、直接拼接
- **全面的数据增强**: 针对不同模态的专门增强技术
- **多任务学习**: 同时进行分类和回归任务
- **模块化设计**: 易于扩展和定制

## 目录结构

```
test_train/
├── train.py              # 主训练脚本
├── data_module.py        # 数据加载和预处理模块
├── model_module.py       # 模型定义模块
├── training_module.py    # 训练和评估模块
├── config_module.py      # 配置管理模块
├── README.md            # 使用说明
└── configs/             # 示例配置文件目录
    ├── baseline.json
    ├── multitask.json
    └── ...
```

## 快速开始

### 1. 安装依赖

```bash
pip install torch torchvision torchaudio
pip install transformers open_clip
pip install pandas scikit-learn librosa
pip install tqdm
```

### 2. 准备数据

确保数据按照以下结构组织：

```
project_root/
├── meta.csv              # 元数据文件
├── Processed/            # 预处理后的数据
│   ├── video_0001/
│   │   ├── 0001/
│   │   │   ├── audio/audio.wav
│   │   │   └── frames/frame_0000.jpg
│   │   └── ...
│   └── ...
└── test_train/           # 训练脚本目录
```

### 3. 运行训练

使用预定义配置：

```bash
# 使用baseline配置（CLIP + Whisper + BERT）
python train.py --config baseline

# 使用多任务学习配置
python train.py --config multitask

# 仅测试模式
python train.py --config baseline --test_only --resume checkpoints/baseline/best_model.pth
```

### 4. 自定义配置

```bash
# 指定不同的模型组合
python train.py --visual_model eva_clip --audio_model hubert --text_model roberta

# 调整训练参数
python train.py --config baseline --batch_size 16 --max_epochs 100

# 使用自定义配置文件
python train.py --config custom --config_file my_config.json
```

## 配置说明

### 预定义配置

- `baseline`: CLIP + Whisper + BERT + 加权融合
- `multitask`: 多任务学习（分类+回归）
- `attention_fusion`: 注意力机制融合
- `eva_clip_whisper_bert`: EVA-CLIP + Whisper + BERT
- `finetune_all`: 微调所有编码器

### 主要配置参数

#### 模型配置
```json
{
  "visual_model": {
    "name": "clip",  // clip, open_clip, eva_clip
    "freeze": true
  },
  "audio_model": {
    "name": "whisper",  // whisper, hubert, wav2vec2
    "freeze": true
  },
  "text_model": {
    "name": "bert",  // bert, roberta, electra
    "freeze": true
  },
  "fusion_method": "weighted_sum"  // weighted_sum, attention, concat
}
```

#### 数据增强配置
```json
{
  "visual_augment": true,
  "audio_augment": true,
  "text_augment": false,
  "audio_noise_injection": 0.1,
  "audio_pitch_shift": 0.1,
  "audio_time_stretch": 1.0
}
```

#### 训练配置
```json
{
  "batch_size": 8,
  "max_epochs": 50,
  "patience": 7,
  "optimizer": {
    "visual_lr": 1e-5,
    "audio_lr": 1e-4,
    "text_lr": 1e-5
  }
}
```

## 数据增强说明

### 视觉增强
- 随机裁剪和缩放
- 随机水平翻转
- 随机旋转（±15度）
- 颜色抖动（亮度、对比度、饱和度、色调）

### 音频增强
- 噪声注入
- 音调变换
- 时间拉伸
- 音量变化

### 文本增强（预留接口）
- 随机遮蔽
- 同义词替换

## 融合策略

### 加权求和 (weighted_sum)
各模态输出按可学习权重加权求和

### 注意力融合 (attention)
使用注意力机制动态计算各模态权重

### 直接拼接 (concat)
将各模态输出直接拼接后通过全连接层

## 多任务学习

支持同时进行情感分类和数值回归：

```bash
python train.py --config multitask
```

会同时预测：
- 分类标签：Positive/Neutral/Negative
- 回归标签：label, label_T, label_A, label_V

## 实验跟踪

训练过程会自动保存：
- 模型checkpoint
- 训练历史
- 测试结果
- 实验配置

所有文件保存在 `checkpoints/{experiment_name}/` 目录下。

## 故障排除

### 常见问题

1. **CUDA内存不足**
   - 减小batch_size
   - 使用梯度累积
   - 冻结更多参数

2. **数据加载错误**
   - 检查Processed目录结构
   - 确认meta.csv路径正确
   - 检查clip_id格式（4位数字）

3. **模型加载失败**
   - 检查网络连接
   - 确认模型名称正确
   - 查看transformers缓存目录

### 调试模式

使用 `--verbose` 参数启用详细输出：

```bash
python train.py --config baseline --verbose
```

## 扩展指南

### 添加新模型

1. 在 `model_module.py` 中实现新的编码器类
2. 在 `config_module.py` 中添加配置选项
3. 更新命令行参数解析

### 添加新融合方法

在 `MultimodalModel` 类的 `forward` 方法中添加新的融合逻辑。

### 自定义数据增强

在 `MultimodalAugmentation` 类中添加新的增强方法。

## 引用

如果使用此代码，请考虑引用相关论文和预训练模型。
