import torch
import torch.nn as nn
from transformers import (
    CLIPModel, CLIPProcessor,
    AutoModel, AutoProcessor,
    BertModel, BertTokenizer,
    RobertaModel, RobertaTokenizer
)
import open_clip


class BaseEncoder(nn.Module):
    """基础编码器类"""

    def __init__(self, model_name, freeze_layers=True):
        super(BaseEncoder, self).__init__()
        self.model_name = model_name
        self.freeze_layers = freeze_layers

    def freeze(self):
        """冻结模型参数"""
        if self.freeze_layers:
            for param in self.parameters():
                param.requires_grad = False

    def unfreeze(self):
        """解冻模型参数"""
        for param in self.parameters():
            param.requires_grad = True


class VisualEncoder(BaseEncoder):
    """视觉编码器"""

    def __init__(self, model_config):
        super(VisualEncoder, self).__init__(
            model_config['name'],
            model_config.get('freeze', True)
        )

        model_name = model_config['name']

        if model_name == 'clip':
            # 使用OpenAI CLIP
            self.model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14")
            self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
            self.feature_dim = 1024
        elif model_name == 'open_clip':
            # 使用open_clip库
            clip_model, _, preprocess = open_clip.create_model_and_transforms(
                model_name="ViT-L-14",
                pretrained="openai"
            )
            self.model = clip_model
            self.processor = preprocess
            self.feature_dim = 1024
        elif model_name == 'eva_clip':
            # 使用EVA CLIP
            clip_model, _, preprocess = open_clip.create_model_and_transforms(
                model_name="EVA02-L-14",
                pretrained="merged2b_s4b_b131k"
            )
            self.model = clip_model
            self.processor = preprocess
            self.feature_dim = 1024
        else:
            raise ValueError(f"Unsupported visual model: {model_name}")

        self.freeze()

    def forward(self, pixel_values):
        """前向传播"""
        if hasattr(self.model, 'vision_model'):
            # CLIP模型
            outputs = self.model.vision_model(pixel_values=pixel_values)
            features = outputs.last_hidden_state[:, 0, :]  # CLS token
        else:
            # open_clip模型
            features = self.model.encode_image(pixel_values)
            if isinstance(features, torch.Tensor) and features.dim() > 2:
                features = features.mean(dim=1)  # 平均池化

        return features


class AudioEncoder(BaseEncoder):
    """音频编码器"""

    def __init__(self, model_config):
        super(AudioEncoder, self).__init__(
            model_config['name'],
            model_config.get('freeze', True)
        )

        model_name = model_config['name']

        if model_name == 'whisper':
            self.processor = AutoProcessor.from_pretrained("openai/whisper-base")
            self.model = AutoModel.from_pretrained("openai/whisper-base").encoder
            self.feature_dim = 512
        elif model_name == 'hubert':
            self.processor = AutoProcessor.from_pretrained("facebook/hubert-base-ls960")
            self.model = AutoModel.from_pretrained("facebook/hubert-base-ls960")
            self.feature_dim = 768
        elif model_name == 'wav2vec2':
            self.processor = AutoProcessor.from_pretrained("facebook/wav2vec2-base-960h")
            self.model = AutoModel.from_pretrained("facebook/wav2vec2-base-960h")
            self.feature_dim = 768
        else:
            raise ValueError(f"Unsupported audio model: {model_name}")

        self.freeze()

    def forward(self, audio_inputs):
        """前向传播"""
        if isinstance(audio_inputs, dict):
            # 已经处理过的输入
            outputs = self.model(**audio_inputs)
        else:
            # 原始音频波形
            inputs = self.processor(
                audio_inputs.cpu().numpy(),
                sampling_rate=16000,
                return_tensors="pt",
                padding=True
            )
            # 移动到正确的设备
            inputs = {k: v.to(audio_inputs.device) for k, v in inputs.items()}
            outputs = self.model(**inputs)

        # 提取特征
        if hasattr(outputs, 'last_hidden_state'):
            features = outputs.last_hidden_state.mean(dim=1)
        else:
            features = outputs.extract_features.mean(dim=1)

        return features


class TextEncoder(BaseEncoder):
    """文本编码器"""

    def __init__(self, model_config):
        super(TextEncoder, self).__init__(
            model_config['name'],
            model_config.get('freeze', True)
        )

        model_name = model_config['name']

        if model_name == 'bert':
            self.model = BertModel.from_pretrained('bert-base-chinese')
            self.tokenizer = BertTokenizer.from_pretrained('bert-base-chinese')
            self.feature_dim = 768
        elif model_name == 'roberta':
            self.model = RobertaModel.from_pretrained('hfl/chinese-roberta-wwm-ext')
            self.tokenizer = BertTokenizer.from_pretrained('hfl/chinese-roberta-wwm-ext')
            self.feature_dim = 768
        elif model_name == 'electra':
            self.model = AutoModel.from_pretrained('hfl/chinese-electra-180g-base-discriminator')
            self.tokenizer = AutoTokenizer.from_pretrained('hfl/chinese-electra-180g-base-discriminator')
            self.feature_dim = 768
        else:
            raise ValueError(f"Unsupported text model: {model_name}")

        self.freeze()

    def forward(self, input_ids, attention_mask):
        """前向传播"""
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)

        if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
            features = outputs.pooler_output
        else:
            features = outputs.last_hidden_state[:, 0, :]  # CLS token

        return features


class MultimodalClassifier(nn.Module):
    """多模态分类器"""

    def __init__(self, input_dim, hidden_dim, num_classes, dropout=0.5):
        super(MultimodalClassifier, self).__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):
        return self.classifier(x)


class MultimodalModel(nn.Module):
    """多模态模型"""

    def __init__(self, config):
        super(MultimodalModel, self).__init__()
        self.config = config

        # 初始化各模态编码器
        self.visual_encoder = VisualEncoder(config['visual_model'])
        self.audio_encoder = AudioEncoder(config['audio_model'])
        self.text_encoder = TextEncoder(config['text_model'])

        # 各模态分类器
        self.visual_classifier = MultimodalClassifier(
            self.visual_encoder.feature_dim,
            config.get('classifier_hidden_dim', 128),
            config.get('num_classes', 3),
            config.get('visual_dropout', 0.5)
        )

        self.audio_classifier = MultimodalClassifier(
            self.audio_encoder.feature_dim,
            config.get('classifier_hidden_dim', 128),
            config.get('num_classes', 3),
            config.get('audio_dropout', 0.5)
        )

        self.text_classifier = MultimodalClassifier(
            self.text_encoder.feature_dim,
            config.get('classifier_hidden_dim', 128),
            config.get('num_classes', 3),
            config.get('text_dropout', 0.5)
        )

        # 融合方式
        self.fusion_method = config.get('fusion_method', 'weighted_sum')
        if self.fusion_method == 'weighted_sum':
            # 可学习权重
            self.fusion_weights = nn.Parameter(
                torch.ones(3) / 3  # 初始化为等权重
            )
        elif self.fusion_method == 'attention':
            # 注意力融合
            self.attention_layer = nn.Sequential(
                nn.Linear(
                    self.visual_encoder.feature_dim +
                    self.audio_encoder.feature_dim +
                    self.text_encoder.feature_dim,
                    128
                ),
                nn.Tanh(),
                nn.Linear(128, 3),
                nn.Softmax(dim=-1)
            )
        elif self.fusion_method == 'concat':
            # 直接拼接
            total_dim = (self.visual_encoder.feature_dim +
                        self.audio_encoder.feature_dim +
                        self.text_encoder.feature_dim)
            self.fusion_classifier = MultimodalClassifier(
                total_dim,
                config.get('classifier_hidden_dim', 128),
                config.get('num_classes', 3),
                config.get('fusion_dropout', 0.5)
            )

    def forward(self, visual_input, audio_input, text_input_ids, text_attention_mask):
        # 提取各模态特征
        visual_features = self.visual_encoder(visual_input)
        audio_features = self.audio_encoder(audio_input)
        text_features = self.text_encoder(text_input_ids, text_attention_mask)

        # 各模态分类
        visual_output = self.visual_classifier(visual_features)
        audio_output = self.audio_classifier(audio_features)
        text_output = self.text_classifier(text_features)

        # 融合
        if self.fusion_method == 'weighted_sum':
            outputs = torch.stack([visual_output, audio_output, text_output], dim=0)
            fused_output = torch.sum(
                outputs * self.fusion_weights.unsqueeze(1).unsqueeze(2),
                dim=0
            )
        elif self.fusion_method == 'attention':
            # 拼接特征用于注意力计算
            concat_features = torch.cat([visual_features, audio_features, text_features], dim=-1)
            attention_weights = self.attention_layer(concat_features)
            attention_weights = attention_weights.unsqueeze(-1)

            outputs = torch.stack([visual_output, audio_output, text_output], dim=0)
            fused_output = torch.sum(outputs * attention_weights, dim=0)
        elif self.fusion_method == 'concat':
            # 直接拼接输出
            concat_output = torch.cat([visual_output, audio_output, text_output], dim=-1)
            fused_output = self.fusion_classifier(concat_output)
        else:
            raise ValueError(f"Unsupported fusion method: {self.fusion_method}")

        return fused_output, {
            'visual_output': visual_output,
            'audio_output': audio_output,
            'text_output': text_output,
            'visual_features': visual_features,
            'audio_features': audio_features,
            'text_features': text_features
        }

    def get_fusion_weights(self):
        """获取融合权重（用于分析）"""
        if self.fusion_method == 'weighted_sum':
            return torch.softmax(self.fusion_weights, dim=0)
        elif self.fusion_method == 'attention':
            return None  # 注意力权重是动态的
        else:
            return None


class MultimodalRegressor(nn.Module):
    """多模态回归模型（用于预测数值标签）"""

    def __init__(self, config):
        super(MultimodalRegressor, self).__init__()
        self.config = config

        # 初始化各模态编码器（复用分类模型的编码器）
        self.visual_encoder = VisualEncoder(config['visual_model'])
        self.audio_encoder = AudioEncoder(config['audio_model'])
        self.text_encoder = TextEncoder(config['text_model'])

        # 数值回归头（预测label, label_T, label_A, label_V）
        feature_dim = (self.visual_encoder.feature_dim +
                      self.audio_encoder.feature_dim +
                      self.text_encoder.feature_dim)

        self.regressor = nn.Sequential(
            nn.Linear(feature_dim, config.get('regressor_hidden_dim', 256)),
            nn.ReLU(),
            nn.Dropout(config.get('regressor_dropout', 0.3)),
            nn.Linear(config.get('regressor_hidden_dim', 256), 4)  # 4个数值标签
        )

    def forward(self, visual_input, audio_input, text_input_ids, text_attention_mask):
        # 提取各模态特征
        visual_features = self.visual_encoder(visual_input)
        audio_features = self.audio_encoder(audio_input)
        text_features = self.text_encoder(text_input_ids, text_attention_mask)

        # 拼接特征
        concat_features = torch.cat([visual_features, audio_features, text_features], dim=-1)

        # 回归预测
        numeric_predictions = self.regressor(concat_features)

        return numeric_predictions


def create_model(config):
    """创建模型的工厂函数"""
    task = config.get('task', 'classification')

    if task == 'classification':
        model = MultimodalModel(config)
    elif task == 'regression':
        model = MultimodalRegressor(config)
    elif task == 'multitask':
        # 多任务学习：同时进行分类和回归
        class MultitaskModel(nn.Module):
            def __init__(self, config):
                super(MultitaskModel, self).__init__()
                self.classification_model = MultimodalModel(config)
                self.regression_model = MultimodalRegressor(config)

            def forward(self, visual_input, audio_input, text_input_ids, text_attention_mask):
                class_output, modal_outputs = self.classification_model(
                    visual_input, audio_input, text_input_ids, text_attention_mask
                )
                reg_output = self.regression_model(
                    visual_input, audio_input, text_input_ids, text_attention_mask
                )
                return class_output, reg_output, modal_outputs

        model = MultitaskModel(config)
    else:
        raise ValueError(f"Unsupported task: {task}")

    return model
