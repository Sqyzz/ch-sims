import torch
import torch.nn as nn
from transformers import CLIPModel, CLIPProcessor, AutoProcessor, AutoModel, BertModel
from torchviz import make_dot

class MultimodalModel(nn.Module):
    def __init__(self):
        super(MultimodalModel, self).__init__()
        self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14")
        self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
        self.video_encoder = self.clip_model.vision_model
        self.video_classifier = nn.Sequential(
            nn.Linear(1024, 128),
            nn.ReLU(),
            nn.Dropout(0.6465),
            nn.Linear(128, 3)
        )

        self.processor = AutoProcessor.from_pretrained("openai/whisper-base")
        self.audio_encoder = AutoModel.from_pretrained("openai/whisper-base").encoder
        self.audio_classifier = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0),
            nn.Linear(128, 3)
        )

        self.text_encoder = BertModel.from_pretrained('bert-base-chinese')
        self.text_classifier = nn.Sequential(
            nn.Linear(768, 128),
            nn.ReLU(),
            nn.Dropout(0.2749),
            nn.Linear(128, 3)
        )

        self.fusion_weights = nn.Parameter(torch.tensor([1.0, 1.0, 1.0]))

    def forward(self, video, audio, text, attention_mask):
        video_features = self.video_encoder(pixel_values=video).last_hidden_state[:, 0, :]
        video_output = self.video_classifier(video_features)

        # 提取音频特征
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)  # 确保音频是二维 [batch, time]
        inputs = self.processor(audio.cpu().numpy(), sampling_rate=16000, return_tensors="pt", padding="max_length")
        input_features = inputs["input_features"].to(audio.device)  # Whisper 需要 mel-spectrogram 作为输入
        audio_outputs = self.audio_encoder(input_features)  # input_features shape: [1, 80, 3000]
        audio_features = audio_outputs.last_hidden_state.mean(dim=1)
        audio_output = self.audio_classifier(audio_features)


        if text.dim() != 2:
            text = text.unsqueeze(0)
        if attention_mask.dim() != 2:
            attention_mask = attention_mask.unsqueeze(0)

        text_features = self.text_encoder(text, attention_mask=attention_mask).pooler_output
        text_output = self.text_classifier(text_features)

        outputs = torch.stack([video_output, audio_output, text_output], dim=0)
        fused_output = torch.sum(outputs * self.fusion_weights.unsqueeze(1).unsqueeze(2), dim=0)
        return fused_output

# 初始化模型
model = MultimodalModel()

# 创建 dummy 输入
video_dummy = torch.randn(1, 3, 224, 224)  # 1 张图像，适配 clip 的输入尺寸
audio_dummy = torch.randn(16000)  # 1 秒音频，16kHz
text_dummy = torch.randint(0, 21128, (1, 32))  # 32 个 token，适配 BERT 中文 vocab
attention_mask_dummy = torch.ones_like(text_dummy)

# 前向传播并生成图
output = model(video_dummy, audio_dummy, text_dummy, attention_mask_dummy)
dot = make_dot(output, params=dict(list(model.named_parameters())))

# 保存为 PNG 文件
dot.format = 'png'
dot.render('model_graph')
