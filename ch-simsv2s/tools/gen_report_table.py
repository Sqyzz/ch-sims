import os
import re
import pandas as pd

# 指定目录
directory = '../reports'  # 替换为你的目录路径

# 初始化一个列表，用于存储所有文件的数据
data = []

# 遍历指定目录下的所有txt文件
for filename in os.listdir(directory):
    if filename.endswith('.txt'):
        file_path = os.path.join(directory, filename)
        with open(file_path, 'r', encoding='utf-8') as file:
            content = file.read()

            # 使用正则表达式匹配数据
            pattern = r"Test Classification Report:\s+precision\s+recall\s+f1-score\s+support\s+Positive\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+)\s+Neutral\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+)\s+Negative\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+)\s+accuracy\s+\s+(\d+\.\d+)\s+\s+(\d+)\s+macro avg\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+)\s+weighted avg\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+)"
            match = re.search(pattern, content)

            if match:
                # 提取匹配到的数据
                positive_precision = float(match.group(1))
                positive_recall = float(match.group(2))
                positive_f1 = float(match.group(3))
                positive_support = int(match.group(4))

                neutral_precision = float(match.group(5))
                neutral_recall = float(match.group(6))
                neutral_f1 = float(match.group(7))
                neutral_support = int(match.group(8))

                negative_precision = float(match.group(9))
                negative_recall = float(match.group(10))
                negative_f1 = float(match.group(11))
                negative_support = int(match.group(12))

                accuracy = float(match.group(13))
                accuracy_support = int(match.group(14))

                macro_avg_precision = float(match.group(15))
                macro_avg_recall = float(match.group(16))
                macro_avg_f1 = float(match.group(17))
                macro_avg_support = int(match.group(18))

                weighted_avg_precision = float(match.group(19))
                weighted_avg_recall = float(match.group(20))
                weighted_avg_f1 = float(match.group(21))
                weighted_avg_support = int(match.group(22))

                model = os.path.splitext(filename)[0]

                # 将数据存储到列表中
                data.append({
                    'Model': model,
                    'Accuracy': accuracy,
                    'Macro Avg Precision': macro_avg_precision,
                    'Macro Avg Recall': macro_avg_recall,
                    'Macro Avg F1': macro_avg_f1,
                    'Weighted Avg Precision': weighted_avg_precision,
                    'Weighted Avg Recall': weighted_avg_recall,
                    'Weighted Avg F1': weighted_avg_f1,
                })

# 将数据存储到DataFrame中
df = pd.DataFrame(data)

# 输出DataFrame
print(df)

# 保存到CSV文件
df.to_csv('classification_report.csv', index=False)