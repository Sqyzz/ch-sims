import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from bayes_opt import BayesianOptimization
from sklearn.metrics import f1_score, classification_report, accuracy_score
from sklearn.model_selection import train_test_split, ParameterGrid
from torch import dropout
from torch.utils.data import Dataset, DataLoader
from transformers import XLMRobertaModel, AutoTokenizer, get_linear_schedule_with_warmup
from tools.generate_sample_test import oversample_neutral_samples

G_best_f1 = 0
previous_best = 0

# 定义数据集类
class TextDataset(Dataset):
    def __init__(self, data, transform=None):
        self.data = data
        self.tokenizer = AutoTokenizer.from_pretrained('xlm-roberta-base')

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
        self.text_encoder = XLMRobertaModel.from_pretrained('xlm-roberta-base')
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
        text_features = text_outputs.pooler_output  # 形状: [batch_size, feature_dim]
        text_output = self.text_classifier(text_features)

        return text_output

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
train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)

# 训练和验证函数
def train(model, dataloader, optimizer, criterion, device,scheduler):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    all_labels = []
    all_preds = []
    for batch in dataloader:
        text = batch['text'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        label = batch['label'].to(device)
        optimizer.zero_grad()
        outputs = model(text, attention_mask)
        loss = criterion(outputs, label)
        loss.backward()
        optimizer.step()
        scheduler.step()
        running_loss += loss.item()
        # 计算准确率
        _, predicted = torch.max(outputs, 1)
        total += label.size(0)
        correct += (predicted == label).sum().item()
        # 收集所有标签和预测结果
        all_labels.extend(label.cpu().numpy())
        all_preds.extend(predicted.cpu().numpy())
    epoch_loss = running_loss / len(dataloader)
    accuracy = correct / total  # 准确率（百分比）
    f1 = f1_score(all_labels, all_preds, average='weighted')  # 计算加权 F1 指标
    return epoch_loss, accuracy, f1

def validate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_labels = []
    all_preds = []
    with torch.no_grad():
        for batch in dataloader:
            text = batch['text'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            label = batch['label'].to(device)

            outputs = model(text, attention_mask)
            loss = criterion(outputs, label)
            running_loss += loss.item()

            # 计算准确率
            _, predicted = torch.max(outputs, 1)

            # 收集所有标签和预测结果
            all_labels.extend(label.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())

    epoch_loss = running_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='weighted')  # 计算加权 F1 指标
    return epoch_loss, accuracy, f1

# 测试函数
def test(model, dataloader, device):
    model.eval()
    correct = 0
    total = 0
    all_labels = []
    all_preds = []
    with torch.no_grad():
        for batch in dataloader:
            text = batch['text'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            label = batch['label'].to(device)

            outputs = model(text, attention_mask)
            _, predicted = torch.max(outputs, 1)
            total += label.size(0)
            correct += (predicted == label).sum().item()

            # 收集所有标签和预测结果
            all_labels.extend(label.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())

    accuracy = correct / total
    test_f1 = f1_score(all_labels, all_preds, average='weighted')  # 计算加权 F1 指标
    report = classification_report(all_labels, all_preds, target_names=["Positive", "Neutral", "Negative"])
    return accuracy, test_f1, report

# 定义目标函数
def objective(learning_rate, decay_rate, drop_rate):
    # 初始化模型、优化器和损失函数
    global G_best_f1
    global previous_best
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TextModel(drop_rate=drop_rate).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=decay_rate)
    criterion = nn.CrossEntropyLoss()

    best_val_f1 = 0.0
    epochs = 30
    patience = 3
    best_epoch = -1
    metrics = []
    num_training_steps = len(train_loader) * epochs
    num_warmup_steps = int(num_training_steps * 0.1)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=num_warmup_steps, num_training_steps=num_training_steps)

    for epoch in range(epochs):
        train_loss, train_acc, train_f1 = train(model, train_loader, optimizer, criterion, device,scheduler)
        val_loss, val_acc, val_f1 = validate(model, val_loader, criterion, device)
        # 保存指标
        metrics.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'train_accuracy': train_acc,
            'train_f1': train_f1,
            'val_loss': val_loss,
            'val_accuracy': val_acc,
            'val_f1': val_f1
        })

        print(f"Epoch {epoch + 1}/{epochs}")
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, Train F1: {train_f1:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            if best_val_f1 > G_best_f1:
                G_best_f1 = best_val_f1
                torch.save(model.state_dict(), './models/roberta.pth')
                print('saved best model')
            best_epoch = epoch
        elif epoch - best_epoch >= patience:
            break
        else:
            print(epoch - best_epoch)
        # 将 metrics 保存为 CSV 文件
    if best_val_f1 > previous_best:
        metrics_df = pd.DataFrame(metrics)
        metrics_df.to_csv(f'./results/roberta.csv', index=False)
        print('saved csv')

    return best_val_f1

# 定义贝叶斯优化的参数范围
pbounds = {
    'learning_rate': (1e-5, 5e-4),
    'decay_rate': (1e-4, 5e-3),
    'drop_rate': (0.3, 0.7)
}

# 初始化贝叶斯优化器
optimizer = BayesianOptimization(
    f=objective,
    pbounds=pbounds,
    random_state=42,
    verbose=2
)

# 动态停止条件：目标函数值的变化小于阈值
threshold = 1e-4
op_patience = 0
# 开始优化
for i in range(10):  # 最大迭代次数
    optimizer.maximize(
        init_points=5 if i == 0 else 0,  # 第一次迭代随机选择一个初始点，后续迭代不再随机选择
        n_iter=1
    )
    current_best = optimizer._space.target[-1]  # 获取当前最优目标函数值

    if previous_best is not None and (current_best - previous_best) < threshold:
        if op_patience >3:
            print("Stopping optimization based on target value threshold.")
            break
        else:
            op_patience += 1
            print(f'Bayesian patience: {op_patience}')
    else:
        op_patience = 0
        print('best', current_best)
        previous_best = current_best

# 输出最佳参数组合
best_params = optimizer.max['params']
print("Best parameters found:")
print(best_params)

# 测试最优模型
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = TextModel().to(device)
model.load_state_dict(torch.load('./models/roberta.pth'))
test_acc, test_f1, test_report = test(model, test_loader, device)
print(f"Test Accuracy: {test_acc:.4f}, Test F1: {test_f1:.4f}")
print("Test Classification Report:")
print(test_report)

import datetime

# 获取当前时间戳
current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
# 将测试报告保存到文本文件
with open('./reports/roberta.txt', 'w') as f:
    f.write(f'lr = {best_params["learning_rate"]}\n')
    f.write(f'dropout = {best_params["drop_rate"]}\n')
    f.write(f'decay = {best_params["decay_rate"]}\n')
    f.write(f"Test Accuracy: {test_acc:.4f}\n")
    f.write(f"Test F1: {test_f1:.4f}\n")
    f.write("Test Classification Report:\n")
    f.write(test_report)
    f.write(f"Timestamp: {current_time}\n")