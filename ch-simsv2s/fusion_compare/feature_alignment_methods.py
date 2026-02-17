"""
多模态特征空间对齐实现
包含4种主要对齐方法的实现和对比
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# 方案1：共享潜在空间
# ============================================================================
class SharedLatentSpaceAlignment(nn.Module):
    """
    将三个不同维度的特征投影到共享潜在空间
    
    流程：
    768D → 512D → shared_dim  (视频)
    512D → 512D → shared_dim  (音频)  
    768D → 512D → shared_dim  (文本)
         ↓
    在shared_dim中进行融合
    """
    def __init__(self, video_dim=768, audio_dim=512, text_dim=768, shared_dim=256):
        super(SharedLatentSpaceAlignment, self).__init__()
        
        print(f"[SharedLatentSpace] 配置：")
        print(f"  Video: {video_dim} → {shared_dim}")
        print(f"  Audio: {audio_dim} → {shared_dim}")
        print(f"  Text:  {text_dim} → {shared_dim}")
        
        # 视频投影
        self.video_proj = nn.Sequential(
            nn.Linear(video_dim, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.3),
            nn.Linear(512, shared_dim)
        )
        
        # 音频投影
        self.audio_proj = nn.Sequential(
            nn.Linear(audio_dim, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.3),
            nn.Linear(512, shared_dim)
        )
        
        # 文本投影
        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.3),
            nn.Linear(512, shared_dim)
        )
        
        # 共享空间融合
        self.shared_space_fusion = nn.Sequential(
            nn.Linear(shared_dim * 3, shared_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(shared_dim * 2, shared_dim)
        )
    
    def forward(self, video_feat, audio_feat, text_feat):
        """
        Args:
            video_feat: [B, 768]
            audio_feat: [B, 512]
            text_feat:  [B, 768]
        Returns:
            aligned: [B, shared_dim] 统一表示
        """
        # 投影
        v_proj = self.video_proj(video_feat)  # [B, shared_dim]
        a_proj = self.audio_proj(audio_feat)  # [B, shared_dim]
        t_proj = self.text_proj(text_feat)    # [B, shared_dim]
        
        # 融合
        combined = torch.cat([v_proj, a_proj, t_proj], dim=1)  # [B, 3*shared_dim]
        aligned = self.shared_space_fusion(combined)  # [B, shared_dim]
        
        return aligned, (v_proj, a_proj, t_proj)


class SharedSpaceLoss(nn.Module):
    """
    共享空间对齐损失：推动投影后的特征相互靠近
    """
    def __init__(self, margin=0.1):
        super(SharedSpaceLoss, self).__init__()
        self.margin = margin
    
    def forward(self, video_proj, audio_proj, text_proj):
        """
        推动三个模态在共享空间中相互靠近
        """
        # L2距离
        va_dist = F.pairwise_distance(video_proj, audio_proj)
        vt_dist = F.pairwise_distance(video_proj, text_proj)
        at_dist = F.pairwise_distance(audio_proj, text_proj)
        
        # Hinge损失：使距离小于margin
        va_loss = torch.clamp(va_dist - self.margin, min=0).mean()
        vt_loss = torch.clamp(vt_dist - self.margin, min=0).mean()
        at_loss = torch.clamp(at_dist - self.margin, min=0).mean()
        
        return va_loss + vt_loss + at_loss


# ============================================================================
# 方案2：特征归一化与缩放
# ============================================================================
class FeatureNormalizationAlignment(nn.Module):
    """
    通过统计方法将特征分布对齐
    
    步骤：
    1. L2归一化：将向量投影到单位球面
    2. 实例归一化：零均值、单位方差
    3. 可学习缩放：学习模态间权重
    """
    def __init__(self, video_dim=768, audio_dim=512, text_dim=768, shared_dim=256):
        super(FeatureNormalizationAlignment, self).__init__()
        
        print(f"[FeatureNormalization] 配置：")
        print(f"  Video: {video_dim} → {shared_dim} (with scaling)")
        print(f"  Audio: {audio_dim} → {shared_dim} (with scaling)")
        print(f"  Text:  {text_dim} → {shared_dim} (with scaling)")
        
        # 投影到统一维度
        self.video_linear = nn.Linear(video_dim, shared_dim)
        self.audio_linear = nn.Linear(audio_dim, shared_dim)
        self.text_linear = nn.Linear(text_dim, shared_dim)
        
        # 可学习的缩放因子（参数化）
        self.video_scale = nn.Parameter(torch.zeros(1))
        self.audio_scale = nn.Parameter(torch.zeros(1))
        self.text_scale = nn.Parameter(torch.zeros(1))
        
        # 融合层
        self.fusion = nn.Linear(shared_dim * 3, shared_dim)
    
    def forward(self, video_feat, audio_feat, text_feat):
        """
        Args:
            video_feat: [B, 768]
            audio_feat: [B, 512]
            text_feat:  [B, 768]
        Returns:
            aligned: [B, shared_dim] 对齐特征
        """
        # 线性投影
        video_proj = self.video_linear(video_feat)  # [B, shared_dim]
        audio_proj = self.audio_linear(audio_feat)  # [B, shared_dim]
        text_proj = self.text_linear(text_feat)     # [B, shared_dim]
        
        # L2归一化
        video_norm = F.normalize(video_proj, p=2, dim=1)
        audio_norm = F.normalize(audio_proj, p=2, dim=1)
        text_norm = F.normalize(text_proj, p=2, dim=1)
        
        # 实例归一化（零均值、单位方差）
        video_mean = video_norm.mean(dim=0, keepdim=True)
        video_std = video_norm.std(dim=0, keepdim=True)
        video_inst = (video_norm - video_mean) / (video_std + 1e-6)
        
        audio_mean = audio_norm.mean(dim=0, keepdim=True)
        audio_std = audio_norm.std(dim=0, keepdim=True)
        audio_inst = (audio_norm - audio_mean) / (audio_std + 1e-6)
        
        text_mean = text_norm.mean(dim=0, keepdim=True)
        text_std = text_norm.std(dim=0, keepdim=True)
        text_inst = (text_norm - text_mean) / (text_std + 1e-6)
        
        # 可学习的缩放
        video_scaled = video_inst * torch.exp(self.video_scale)
        audio_scaled = audio_inst * torch.exp(self.audio_scale)
        text_scaled = text_inst * torch.exp(self.text_scale)
        
        # 融合
        combined = torch.cat([video_scaled, audio_scaled, text_scaled], dim=1)
        aligned = self.fusion(combined)  # [B, shared_dim]
        
        # 最终L2归一化
        aligned = F.normalize(aligned, p=2, dim=1)
        
        return aligned, (video_inst, audio_inst, text_inst)


# ============================================================================
# 方案3：对比学习对齐
# ============================================================================
class ContrastiveModalityAlignment(nn.Module):
    """
    对比学习框架：在特征空间中对齐模态
    - 正对：同一样本的三个模态
    - 负对：不同样本的模态
    """
    def __init__(self, video_dim=768, audio_dim=512, text_dim=768, 
                 shared_dim=256, temperature=0.07):
        super(ContrastiveModalityAlignment, self).__init__()
        
        print(f"[ContrastiveLearning] 配置：")
        print(f"  Video: {video_dim} → {shared_dim}")
        print(f"  Audio: {audio_dim} → {shared_dim}")
        print(f"  Text:  {text_dim} → {shared_dim}")
        print(f"  Temperature: {temperature}")
        
        self.shared_dim = shared_dim
        self.temperature = temperature
        
        # 各模态编码器
        self.video_encoder = nn.Sequential(
            nn.Linear(video_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, shared_dim)
        )
        
        self.audio_encoder = nn.Sequential(
            nn.Linear(audio_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, shared_dim)
        )
        
        self.text_encoder = nn.Sequential(
            nn.Linear(text_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, shared_dim)
        )
    
    def forward(self, video_feat, audio_feat, text_feat):
        """
        投影到共享空间（L2归一化）
        """
        z_v = F.normalize(self.video_encoder(video_feat), dim=1)
        z_a = F.normalize(self.audio_encoder(audio_feat), dim=1)
        z_t = F.normalize(self.text_encoder(text_feat), dim=1)
        
        return z_v, z_a, z_t


class TripleModalityContrastiveLoss(nn.Module):
    """
    三模态对比损失
    
    对于每个样本作为anchor，同样本的其他两个模态是正样本，
    其他样本的所有模态是负样本
    """
    def __init__(self, temperature=0.07):
        super(TripleModalityContrastiveLoss, self).__init__()
        self.temperature = temperature
    
    def forward(self, z_video, z_audio, z_text):
        """
        Args:
            z_video: [B, shared_dim] 视频投影
            z_audio: [B, shared_dim] 音频投影
            z_text:  [B, shared_dim] 文本投影
        Returns:
            loss: 标量对比损失
        """
        batch_size = z_video.size(0)
        device = z_video.device
        
        # 计算相似度矩阵（余弦相似度）
        # [B, B]
        va_sim = torch.mm(z_video, z_audio.t()) / self.temperature
        vt_sim = torch.mm(z_video, z_text.t()) / self.temperature
        av_sim = torch.mm(z_audio, z_video.t()) / self.temperature
        at_sim = torch.mm(z_audio, z_text.t()) / self.temperature
        tv_sim = torch.mm(z_text, z_video.t()) / self.temperature
        ta_sim = torch.mm(z_text, z_audio.t()) / self.temperature
        
        # 构建标签（对角线为1）
        labels = torch.arange(batch_size, device=device)
        
        # 视频-音频对齐损失
        va_logits = torch.cat([va_sim, vt_sim], dim=1)  # [B, 2B]
        va_labels = labels  # 第一个B中找正样本
        va_loss = F.cross_entropy(va_logits, va_labels)
        
        # 音频-视频对齐损失
        av_logits = torch.cat([av_sim, at_sim], dim=1)  # [B, 2B]
        av_labels = labels
        av_loss = F.cross_entropy(av_logits, av_labels)
        
        # 文本-视频对齐损失
        tv_logits = torch.cat([tv_sim, ta_sim], dim=1)  # [B, 2B]
        tv_labels = labels
        tv_loss = F.cross_entropy(tv_logits, tv_labels)
        
        # 总损失
        loss = (va_loss + av_loss + tv_loss) / 3.0
        
        return loss


# ============================================================================
# 方案4：混合对齐（推荐）
# ============================================================================
class HybridModalityAlignment(nn.Module):
    """
    混合对齐策略：结合模态特异性和共享表示
    
    架构：
    ├─ 共享空间 (维度小) → 捕捉跨模态共性
    ├─ 模态特异空间 → 保留模态特有信息
    └─ 融合层 → 结合两者
    """
    def __init__(self, video_dim=768, audio_dim=512, text_dim=768,
                 shared_dim=128, specific_dim=64):
        super(HybridModalityAlignment, self).__init__()
        
        print(f"[HybridAlignment] 配置：")
        print(f"  Shared Space: {shared_dim}")
        print(f"  Specific Space: {specific_dim} per modality")
        print(f"  Total: {shared_dim} + {specific_dim}*3 = {shared_dim + specific_dim*3}")
        
        self.shared_dim = shared_dim
        self.specific_dim = specific_dim
        
        # ===== 共享空间投影 =====
        self.video_shared = nn.Sequential(
            nn.Linear(video_dim, 256),
            nn.ReLU(),
            nn.Linear(256, shared_dim)
        )
        
        self.audio_shared = nn.Sequential(
            nn.Linear(audio_dim, 256),
            nn.ReLU(),
            nn.Linear(256, shared_dim)
        )
        
        self.text_shared = nn.Sequential(
            nn.Linear(text_dim, 256),
            nn.ReLU(),
            nn.Linear(256, shared_dim)
        )
        
        # ===== 模态特异投影 =====
        self.video_specific = nn.Sequential(
            nn.Linear(video_dim, 256),
            nn.ReLU(),
            nn.Linear(256, specific_dim)
        )
        
        self.audio_specific = nn.Sequential(
            nn.Linear(audio_dim, 256),
            nn.ReLU(),
            nn.Linear(256, specific_dim)
        )
        
        self.text_specific = nn.Sequential(
            nn.Linear(text_dim, 256),
            nn.ReLU(),
            nn.Linear(256, specific_dim)
        )
        
        # ===== 共享空间融合 =====
        self.shared_fusion = nn.Sequential(
            nn.Linear(shared_dim * 3, shared_dim * 2),
            nn.ReLU(),
            nn.BatchNorm1d(shared_dim * 2),
            nn.Linear(shared_dim * 2, shared_dim)
        )
        
        # ===== 最终融合 =====
        total_dim = shared_dim + specific_dim * 3
        self.final_fusion = nn.Sequential(
            nn.Linear(total_dim, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.3),
            nn.Linear(256, 128)
        )
    
    def forward(self, video_feat, audio_feat, text_feat):
        """
        Args:
            video_feat: [B, 768]
            audio_feat: [B, 512]
            text_feat:  [B, 768]
        Returns:
            aligned: [B, 128] 混合表示
            details: 各空间的投影
        """
        # ===== 共享空间投影 =====
        v_shared = F.relu(self.video_shared(video_feat))    # [B, shared_dim]
        a_shared = F.relu(self.audio_shared(audio_feat))    # [B, shared_dim]
        t_shared = F.relu(self.text_shared(text_feat))      # [B, shared_dim]
        
        # ===== 共享空间融合（这是对齐发生的地方！）=====
        shared_cat = torch.cat([v_shared, a_shared, t_shared], dim=1)
        shared_fused = self.shared_fusion(shared_cat)  # [B, shared_dim]
        
        # ===== 模态特异投影 =====
        v_specific = F.relu(self.video_specific(video_feat))    # [B, specific_dim]
        a_specific = F.relu(self.audio_specific(audio_feat))    # [B, specific_dim]
        t_specific = F.relu(self.text_specific(text_feat))      # [B, specific_dim]
        
        # ===== 融合共享和特异信息 =====
        final_cat = torch.cat([
            shared_fused,   # [B, shared_dim]
            v_specific,     # [B, specific_dim]
            a_specific,     # [B, specific_dim]
            t_specific      # [B, specific_dim]
        ], dim=1)
        
        aligned = self.final_fusion(final_cat)  # [B, 128]
        
        return aligned, {
            'shared_fused': shared_fused,
            'v_shared': v_shared, 'a_shared': a_shared, 't_shared': t_shared,
            'v_specific': v_specific, 'a_specific': a_specific, 't_specific': t_specific
        }


# ============================================================================
# 对齐评估工具
# ============================================================================
def evaluate_alignment_quality(z_video, z_audio, z_text):
    """
    评估多模态对齐质量
    
    指标：
    1. 模态内聚度：同样本不同模态投影的距离
    2. 样本间分离度：不同样本相同模态的距离
    3. 对齐指数：两者的比值
    """
    batch_size = z_video.size(0)
    device = z_video.device
    
    # 1. 模态内聚度（越小越好）
    va_distance = torch.norm(z_video - z_audio, dim=1)
    vt_distance = torch.norm(z_video - z_text, dim=1)
    at_distance = torch.norm(z_audio - z_text, dim=1)
    
    intra_coherence = (va_distance.mean() + vt_distance.mean() + at_distance.mean()) / 3
    
    # 2. 样本间分离度（越大越好）
    video_dists = []
    for i in range(min(batch_size, 10)):  # 只计算部分以节省计算
        for j in range(i+1, min(batch_size, 10)):
            video_dists.append(torch.norm(z_video[i] - z_video[j]).item())
    
    inter_separation = sum(video_dists) / len(video_dists) if video_dists else 1.0
    
    # 3. 对齐指数
    alignment_index = inter_separation / (intra_coherence.item() + 1e-6)
    
    return {
        'intra_coherence': intra_coherence.item(),
        'inter_separation': inter_separation,
        'alignment_index': alignment_index,
        'va_distance': va_distance.mean().item(),
        'vt_distance': vt_distance.mean().item(),
        'at_distance': at_distance.mean().item(),
    }


def print_alignment_metrics(metrics, name=""):
    """
    打印对齐指标
    """
    print(f"\n{'='*60}")
    print(f"对齐质量评估 {name}")
    print(f"{'='*60}")
    print(f"模态内聚度 (越小越好): {metrics['intra_coherence']:.4f}")
    print(f"  - 视频-音频距离: {metrics['va_distance']:.4f}")
    print(f"  - 视频-文本距离: {metrics['vt_distance']:.4f}")
    print(f"  - 音频-文本距离: {metrics['at_distance']:.4f}")
    print(f"样本间分离度 (越大越好): {metrics['inter_separation']:.4f}")
    print(f"对齐指数 (越大越好): {metrics['alignment_index']:.4f}")
    print(f"{'='*60}\n")


# ============================================================================
# 测试代码
# ============================================================================
if __name__ == '__main__':
    print("\n" + "="*60)
    print("多模态特征空间对齐方法对比")
    print("="*60 + "\n")
    
    # 模拟数据
    batch_size = 32
    video_feat = torch.randn(batch_size, 768)
    audio_feat = torch.randn(batch_size, 512)
    text_feat = torch.randn(batch_size, 768)
    
    # 方案1：共享潜在空间
    print("\n" + "▶" * 30)
    print("方案1: 共享潜在空间")
    print("▶" * 30)
    model1 = SharedLatentSpaceAlignment(shared_dim=128)
    aligned1, proj1 = model1(video_feat, audio_feat, text_feat)
    loss1 = SharedSpaceLoss()(proj1[0], proj1[1], proj1[2])
    metrics1 = evaluate_alignment_quality(proj1[0], proj1[1], proj1[2])
    print(f"输出形状: {aligned1.shape}")
    print(f"对齐损失: {loss1.item():.4f}")
    print_alignment_metrics(metrics1, "(方案1)")
    
    # 方案2：特征归一化
    print("\n" + "▶" * 30)
    print("方案2: 特征归一化与缩放")
    print("▶" * 30)
    model2 = FeatureNormalizationAlignment(shared_dim=128)
    aligned2, norm2 = model2(video_feat, audio_feat, text_feat)
    metrics2 = evaluate_alignment_quality(norm2[0], norm2[1], norm2[2])
    print(f"输出形状: {aligned2.shape}")
    print_alignment_metrics(metrics2, "(方案2)")
    
    # 方案3：对比学习
    print("\n" + "▶" * 30)
    print("方案3: 对比学习")
    print("▶" * 30)
    model3 = ContrastiveModalityAlignment(shared_dim=128)
    z_v, z_a, z_t = model3(video_feat, audio_feat, text_feat)
    loss3 = TripleModalityContrastiveLoss()(z_v, z_a, z_t)
    metrics3 = evaluate_alignment_quality(z_v, z_a, z_t)
    print(f"输出形状: {z_v.shape}")
    print(f"对比损失: {loss3.item():.4f}")
    print_alignment_metrics(metrics3, "(方案3)")
    
    # 方案4：混合对齐
    print("\n" + "▶" * 30)
    print("方案4: 混合对齐 (推荐)")
    print("▶" * 30)
    model4 = HybridModalityAlignment(shared_dim=128, specific_dim=64)
    aligned4, details4 = model4(video_feat, audio_feat, text_feat)
    metrics4 = evaluate_alignment_quality(
        details4['v_shared'], 
        details4['a_shared'], 
        details4['t_shared']
    )
    print(f"输出形状: {aligned4.shape}")
    print_alignment_metrics(metrics4, "(方案4)")
    
    # 对比总结
    print("\n" + "="*60)
    print("对齐指数对比（越高越好）")
    print("="*60)
    print(f"方案1 (共享潜在空间):  {metrics1['alignment_index']:.4f}")
    print(f"方案2 (特征归一化):    {metrics2['alignment_index']:.4f}")
    print(f"方案3 (对比学习):      {metrics3['alignment_index']:.4f}")
    print(f"方案4 (混合对齐):      {metrics4['alignment_index']:.4f} ⭐")
    print("="*60 + "\n")

