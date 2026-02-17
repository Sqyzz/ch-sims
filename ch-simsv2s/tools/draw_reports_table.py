import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# 读取数据
df = pd.read_csv('classification_report.csv')

# 设置字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 设置图像尺寸
plt.figure(figsize=(14, 8))

# 准备数据
data = df.set_index('Model')

# 创建注释文本
annot = data.applymap(lambda x: f'{x:.2f}')

# 创建热力图
ax = sns.heatmap(
    data,
    annot=annot,
    fmt='',
    cmap='coolwarm',
    linewidths=0.5,
    cbar_kws={'label': '值'},
    annot_kws={"size": 10}  # 设置统一大小，后面再局部加粗
)

# 加粗每3行的分割线
for i in range(3, len(data), 3):
    ax.hlines(i, *ax.get_xlim(), linewidth=2, colors='black')

# ==========================
# 计算每3行中每列最大值的位置
# ==========================
highlight_positions = set()

for i in range(0, len(data), 3):
    chunk = data.iloc[i:i+3]
    for col_idx, col in enumerate(data.columns):
        max_row_label = chunk[col].idxmax()
        max_row_index = data.index.get_loc(max_row_label)
        highlight_positions.add((max_row_index, col_idx))  # (y, x)

# ==========================
# 遍历注释文字并加粗对应字体
# ==========================
for text in ax.texts:
    x = int(text.get_position()[0])
    y = int(text.get_position()[1])
    if (y, x) in highlight_positions:
        text.set_weight('bold')

# 设置标题和标签
plt.title('模型性能对比热力图', fontsize=16)
plt.xlabel('指标', fontsize=14)
plt.ylabel('模型', fontsize=14)

plt.tight_layout()
plt.savefig('model_performance_heatmap.png', dpi=300)
plt.show()
