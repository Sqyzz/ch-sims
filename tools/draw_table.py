import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# 假设你的 CSV 文件名为 'data.csv'
# 如果数据已经是一个 DataFrame，可以直接使用 df
df = pd.read_csv('classification_report.csv')

# 设置字体以支持中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']  # 或者其他支持中文的字体
plt.rcParams['axes.unicode_minus'] = False

# 创建一个热力图
plt.figure(figsize=(14, 8))
ax = sns.heatmap(df.set_index('Model'), annot=True, cmap='coolwarm', fmt='.2f', linewidths=.5, cbar_kws={'label': '值'})

# 设置标题和标签
plt.title('模型性能对比热力图', fontsize=16)
plt.xlabel('指标', fontsize=14)
plt.ylabel('模型', fontsize=14)

# 调整布局
plt.tight_layout()

# 保存图片
plt.savefig('model_performance_heatmap.png', dpi=300)  # 保存为 PNG 文件，分辨率设置为 300 DPI

# 显示图像
plt.show()