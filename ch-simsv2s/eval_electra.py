import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from bayes_opt import BayesianOptimization
from sklearn.metrics import f1_score, classification_report, accuracy_score
from sklearn.model_selection import train_test_split, ParameterGrid
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from tools.generate_sample_test import oversample_neutral_samples

# 定义数据集类
class TextDataset(Dataset):
    def __init__(self, data, transform=None):
        self.data = data
        self.tokenizer = AutoTokenizer.from_pretrained('hfl/chinese-electra-base-discriminator')

        # 定义标签映射
        self.label_mapping = {
            "Positive": 0,
            "Neutral": 1,
            "Negative": 2
        }

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        text = self.data.iloc[idx, 2]
        label = self.data.iloc[idx, 7]

        # 将字符串标签映射为整数
        label = self.label_mapping.get(label, -1)  # 如果标签不在映射中，返回 -1
        if label == -1:
            raise ValueError(f"Unknown label: {label}")

        # 文本处理
        inputs = self.tokenizer(text, return_tensors='pt', max_length=128, truncation=True, padding='max_length')
        input_ids = inputs['input_ids'].squeeze(0)
        attention_mask = inputs['attention_mask'].squeeze(0)

        return {
            'text': input_ids,
            'attention_mask': attention_mask,
            'label': torch.tensor(label, dtype=torch.long)
        }

# 定义模型
class TextModel(nn.Module):
    def __init__(self,drop_rate = 0.0):
        super(TextModel, self).__init__()
        # 使用FacebookAI/xlm-roberta-base作为文本特征提取器
        self.text_encoder = AutoModel.from_pretrained('hfl/chinese-electra-base-discriminator')
        self.text_classifier = nn.Sequential(
            nn.Linear(768, 256),  # XLM-RoBERTa的输出维度为768
            nn.ReLU(),
            nn.Dropout(drop_rate),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(drop_rate),
            nn.Linear(128, 3)
        )

    def forward(self, text, attention_mask):
        # 提取文本特征
        text_outputs = self.text_encoder(text, attention_mask=attention_mask)
        text_features = text_outputs.last_hidden_state[:, 0, :]  # 形状: [batch_size, hidden_size]
        text_output = self.text_classifier(text_features)

        return text_output

# 测试函数
def test(model, dataloader, device):
    model.eval()
    all_labels = []
    all_preds = []
    with torch.no_grad():
        for batch in dataloader:
            text = batch['text'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            label = batch['label'].to(device)

            outputs = model(text, attention_mask)
            _, predicted = torch.max(outputs, 1)

            # 收集所有标签和预测结果
            all_labels.extend(label.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())

    accuracy = accuracy_score(all_labels, all_preds)
    test_f1 = f1_score(all_labels, all_preds, average='weighted')  # 计算加权 F1 指标
    report = classification_report(all_labels, all_preds, target_names=["Positive", "Neutral", "Negative"])
    return accuracy, test_f1, report

# 数据加载
# csv_file = 'meta.csv'  # 替换为你的CSV文件路径
data = oversample_neutral_samples('./meta.csv')
# 划分训练集、验证集和测试集
# 假设划分比例为：训练集 70%，验证集 20%，测试集 10%
train_data, temp_data = train_test_split(data, test_size=0.3, random_state=42,stratify=data.iloc[:,7])  # 划分出 70% 的训练集
val_data, test_data = train_test_split(temp_data, test_size=1/3, random_state=42,stratify=temp_data.iloc[:,7])  # 将剩余 30% 划分为验证集和测试集


# 输出各数据集的大小
print('Train data:', len(train_data))
print('Validation data:', len(val_data))
print('Test data:', len(test_data))

# 数据集实例化
train_dataset = TextDataset(train_data)
val_dataset = TextDataset(val_data)
test_dataset = TextDataset(test_data)

# 数据加载器
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# 测试最优模型
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = TextModel().to(device)
model.load_state_dict(torch.load('./models/electra-base.pth'))
test_acc, test_f1, test_report = test(model, test_loader, device)
print(f"Test Accuracy: {test_acc:.4f}, Test F1: {test_f1:.4f}")
print("Test Classification Report:")
print(test_report)

import datetime

# 获取当前时间戳
current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
# 将测试报告保存到文本文件
with open('./reports/electra-base.txt', 'w') as f:
    f.write(f"Test Accuracy: {test_acc:.4f}\n")
    f.write(f"Test F1: {test_f1:.4f}\n")
    f.write("Test Classification Report:\n")
    f.write(test_report)
    f.write(f"Timestamp: {current_time}\n")