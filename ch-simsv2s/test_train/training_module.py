import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
import numpy as np
from sklearn.metrics import f1_score, classification_report, mean_absolute_error, mean_squared_error
import logging
from tqdm import tqdm
import json
import time
from datetime import datetime


class EarlyStopping:
    """早停机制"""

    def __init__(self, patience=7, min_delta=0, restore_best_weights=True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_loss = None
        self.counter = 0
        self.best_weights = None

    def __call__(self, val_loss, model):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.save_checkpoint(model)
        elif val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.save_checkpoint(model)
        else:
            self.counter += 1

        if self.counter >= self.patience:
            if self.restore_best_weights:
                self.restore_checkpoint(model)
            return True
        return False

    def save_checkpoint(self, model):
        """保存最佳模型权重"""
        self.best_weights = {k: v.cpu() for k, v in model.state_dict().items()}

    def restore_checkpoint(self, model):
        """恢复最佳模型权重"""
        if self.best_weights:
            model.load_state_dict(self.best_weights)


class ModelTrainer:
    """模型训练器"""

    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.setup_logging()

        # 训练配置
        self.max_epochs = config.get('max_epochs', 50)
        self.patience = config.get('patience', 7)
        self.save_dir = config.get('save_dir', 'checkpoints')

        # 创建保存目录
        os.makedirs(self.save_dir, exist_ok=True)

        # 损失权重（用于多任务学习）
        self.classification_weight = config.get('classification_weight', 1.0)
        self.regression_weight = config.get('regression_weight', 0.5)

    def setup_logging(self):
        """设置日志"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('training.log'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)

    def create_optimizer(self, model):
        """创建优化器"""
        optimizer_config = self.config.get('optimizer', {})

        if optimizer_config.get('name', 'adam') == 'adam':
            optimizer = optim.Adam([
                # 编码器参数
                {'params': model.visual_encoder.parameters(),
                 'lr': optimizer_config.get('visual_lr', 1e-5),
                 'weight_decay': optimizer_config.get('visual_decay', 1e-4)},
                {'params': model.audio_encoder.parameters(),
                 'lr': optimizer_config.get('audio_lr', 1e-4),
                 'weight_decay': optimizer_config.get('audio_decay', 1e-2)},
                {'params': model.text_encoder.parameters(),
                 'lr': optimizer_config.get('text_lr', 1e-5),
                 'weight_decay': optimizer_config.get('text_decay', 1e-4)},

                # 分类器参数
                {'params': [p for name, p in model.named_parameters()
                           if 'classifier' in name and p.requires_grad],
                 'lr': optimizer_config.get('classifier_lr', 1e-4),
                 'weight_decay': optimizer_config.get('classifier_decay', 0.0)},

                # 融合参数
                {'params': [p for name, p in model.named_parameters()
                           if 'fusion' in name and p.requires_grad],
                 'lr': optimizer_config.get('fusion_lr', 1e-4),
                 'weight_decay': 0.0}
            ])
        else:
            # 默认AdamW
            optimizer = optim.AdamW(
                model.parameters(),
                lr=optimizer_config.get('lr', 1e-4),
                weight_decay=optimizer_config.get('weight_decay', 1e-4)
            )

        return optimizer

    def create_scheduler(self, optimizer):
        """创建学习率调度器"""
        scheduler_config = self.config.get('scheduler', {})

        if scheduler_config.get('name', 'plateau') == 'plateau':
            scheduler = ReduceLROnPlateau(
                optimizer,
                mode='min',
                factor=scheduler_config.get('factor', 0.1),
                patience=scheduler_config.get('patience', 3),
                min_lr=scheduler_config.get('min_lr', 1e-8)
            )
        elif scheduler_config.get('name') == 'cosine':
            scheduler = CosineAnnealingLR(
                optimizer,
                T_max=scheduler_config.get('T_max', 10),
                eta_min=scheduler_config.get('eta_min', 1e-8)
            )
        else:
            scheduler = None

        return scheduler

    def train_epoch(self, model, dataloader, optimizer, criterion, device):
        """训练一个epoch"""
        model.train()
        running_loss = 0.0
        total_samples = 0

        progress_bar = tqdm(dataloader, desc='Training')
        for batch in progress_bar:
            # 获取数据
            visual = batch['video'].to(device)
            audio = batch['audio'].to(device)
            text_input_ids = batch['text_input_ids'].to(device)
            text_attention_mask = batch['text_attention_mask'].to(device)
            labels = batch['label'].to(device)

            # 多任务标签
            if 'numeric_labels' in batch:
                numeric_labels = {k: v.to(device) for k, v in batch['numeric_labels'].items()}

            # 前向传播
            optimizer.zero_grad()

            if hasattr(model, 'classification_model'):  # 多任务模型
                class_output, reg_output, _ = model(
                    visual, audio, text_input_ids, text_attention_mask
                )

                # 计算损失
                class_loss = criterion['classification'](class_output, labels)
                reg_loss = 0
                for label_name, label_tensor in numeric_labels.items():
                    reg_loss += criterion['regression'](reg_output[:, self.numeric_label_indices[label_name]], label_tensor)
                reg_loss /= len(numeric_labels)

                loss = self.classification_weight * class_loss + self.regression_weight * reg_loss
            else:  # 单任务模型
                if self.config.get('task') == 'regression':
                    output = model(visual, audio, text_input_ids, text_attention_mask)
                    loss = criterion(output, torch.stack(list(numeric_labels.values()), dim=1))
                else:  # 分类
                    output, _ = model(visual, audio, text_input_ids, text_attention_mask)
                    loss = criterion(output, labels)

            # 反向传播
            loss.backward()
            optimizer.step()

            # 统计
            running_loss += loss.item() * labels.size(0)
            total_samples += labels.size(0)

            progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})

        epoch_loss = running_loss / total_samples
        return epoch_loss

    def validate(self, model, dataloader, criterion, device):
        """验证模型"""
        model.eval()
        running_loss = 0.0
        all_labels = []
        all_preds = []
        total_samples = 0

        with torch.no_grad():
            for batch in tqdm(dataloader, desc='Validating'):
                # 获取数据
                visual = batch['video'].to(device)
                audio = batch['audio'].to(device)
                text_input_ids = batch['text_input_ids'].to(device)
                text_attention_mask = batch['text_attention_mask'].to(device)
                labels = batch['label'].to(device)

                # 前向传播
                if hasattr(model, 'classification_model'):  # 多任务模型
                    class_output, reg_output, _ = model(
                        visual, audio, text_input_ids, text_attention_mask
                    )
                    loss = criterion['classification'](class_output, labels)
                    preds = torch.argmax(class_output, dim=1)
                else:  # 单任务模型
                    if self.config.get('task') == 'regression':
                        output = model(visual, audio, text_input_ids, text_attention_mask)
                        loss = criterion(output, torch.stack(list(batch['numeric_labels'].values()), dim=1).to(device))
                        preds = output  # 回归输出
                    else:  # 分类
                        output, _ = model(visual, audio, text_input_ids, text_attention_mask)
                        loss = criterion(output, labels)
                        preds = torch.argmax(output, dim=1)

                # 统计
                running_loss += loss.item() * labels.size(0)
                total_samples += labels.size(0)

                if self.config.get('task') != 'regression':
                    all_labels.extend(labels.cpu().numpy())
                    all_preds.extend(preds.cpu().numpy())

        epoch_loss = running_loss / total_samples

        if self.config.get('task') == 'regression':
            return epoch_loss, None, None
        else:
            accuracy = np.mean(np.array(all_preds) == np.array(all_labels))
            f1 = f1_score(all_labels, all_preds, average='weighted')
            return epoch_loss, accuracy, f1

    def test(self, model, dataloader, device):
        """测试模型"""
        model.eval()
        all_labels = []
        all_preds = []
        all_outputs = []
        modal_outputs = {'visual': [], 'audio': [], 'text': []}

        with torch.no_grad():
            for batch in tqdm(dataloader, desc='Testing'):
                visual = batch['video'].to(device)
                audio = batch['audio'].to(device)
                text_input_ids = batch['text_input_ids'].to(device)
                text_attention_mask = batch['text_attention_mask'].to(device)
                labels = batch['label'].to(device)

                # 前向传播
                if hasattr(model, 'classification_model'):  # 多任务模型
                    class_output, reg_output, modal_data = model(
                        visual, audio, text_input_ids, text_attention_mask
                    )
                    output = class_output
                else:
                    output, modal_data = model(visual, audio, text_input_ids, text_attention_mask)

                preds = torch.argmax(output, dim=1)

                # 收集结果
                all_labels.extend(labels.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())
                all_outputs.extend(output.cpu().numpy())

                if modal_data:
                    modal_outputs['visual'].extend(modal_data['visual_output'].cpu().numpy())
                    modal_outputs['audio'].extend(modal_data['audio_output'].cpu().numpy())
                    modal_outputs['text'].extend(modal_data['text_output'].cpu().numpy())

        # 计算指标
        accuracy = np.mean(np.array(all_preds) == np.array(all_labels))
        f1 = f1_score(all_labels, all_preds, average='weighted')

        results = {
            'accuracy': accuracy,
            'f1_score': f1,
            'classification_report': classification_report(all_labels, all_preds,
                                                         target_names=['Positive', 'Neutral', 'Negative']),
            'predictions': all_preds,
            'labels': all_labels,
            'outputs': all_outputs,
            'modal_outputs': modal_outputs
        }

        return results

    def save_model(self, model, epoch, loss, save_path=None):
        """保存模型"""
        if save_path is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            save_path = os.path.join(self.save_dir, f'model_epoch_{epoch}_{timestamp}.pth')

        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'loss': loss,
            'config': self.config
        }, save_path)

        self.logger.info(f"Model saved to {save_path}")
        return save_path

    def load_model(self, model, load_path):
        """加载模型"""
        checkpoint = torch.load(load_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        self.logger.info(f"Model loaded from {load_path}")
        return checkpoint

    def train(self, model, train_loader, val_loader):
        """完整的训练流程"""
        self.logger.info("Starting training...")

        # 初始化
        model = model.to(self.device)
        optimizer = self.create_optimizer(model)
        scheduler = self.create_scheduler(optimizer)

        # 损失函数
        if self.config.get('task') == 'regression':
            criterion = nn.MSELoss()
        elif self.config.get('task') == 'multitask':
            criterion = {
                'classification': nn.CrossEntropyLoss(),
                'regression': nn.MSELoss()
            }
            # 为回归任务设置标签索引
            self.numeric_label_indices = {'label': 0, 'label_T': 1, 'label_A': 2, 'label_V': 3}
        else:  # 分类
            criterion = nn.CrossEntropyLoss()

        # 早停
        early_stopping = EarlyStopping(patience=self.patience)

        # 训练历史
        history = {
            'train_loss': [],
            'val_loss': [],
            'val_accuracy': [],
            'val_f1': []
        }

        best_model_path = None

        for epoch in range(self.max_epochs):
            self.logger.info(f"Epoch {epoch + 1}/{self.max_epochs}")

            # 训练
            train_loss = self.train_epoch(model, train_loader, optimizer, criterion, self.device)
            self.logger.info(f"Train Loss: {train_loss:.4f}")

            # 验证
            if self.config.get('task') == 'regression':
                val_loss, _, _ = self.validate(model, val_loader, criterion, self.device)
                val_accuracy, val_f1 = None, None
            else:
                val_loss, val_accuracy, val_f1 = self.validate(model, val_loader, criterion, self.device)

            self.logger.info(f"Val Loss: {val_loss:.4f}")
            if val_accuracy is not None:
                self.logger.info(f"Val Accuracy: {val_accuracy:.4f}, Val F1: {val_f1:.4f}")

            # 记录历史
            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            history['val_accuracy'].append(val_accuracy)
            history['val_f1'].append(val_f1)

            # 学习率调度
            if scheduler:
                if isinstance(scheduler, ReduceLROnPlateau):
                    scheduler.step(val_loss)
                else:
                    scheduler.step()

            # 保存最佳模型
            if epoch == 0 or val_loss < min(history['val_loss'][:-1]):
                best_model_path = self.save_model(model, epoch + 1, val_loss)

            # 早停检查
            if early_stopping(val_loss, model):
                self.logger.info("Early stopping triggered")
                break

        # 保存训练历史
        history_path = os.path.join(self.save_dir, 'training_history.json')
        with open(history_path, 'w') as f:
            json.dump(history, f, indent=2)

        self.logger.info("Training completed!")
        return best_model_path, history
