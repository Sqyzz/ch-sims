import pandas as pd

# 读取数据
file_path = '../meta.csv'
data = pd.read_csv(file_path)

# 样本数量
total_samples = len(data)

# 情感类别分布
annotation_distribution = data['annotation'].value_counts().to_dict()

# 文本长度范围
text_lengths = data['text'].apply(len)
min_text_length = text_lengths.min()
max_text_length = text_lengths.max()

# 标签分布
label_T_distribution = data['label_T'].describe()
label_A_distribution = data['label_A'].describe()
label_V_distribution = data['label_V'].describe()

# 数据模式分布
mode_distribution = data['mode'].value_counts().to_dict()

# 打印统计结果
print("样本数量:", total_samples)
print("情感类别分布:", annotation_distribution)
print("文本长度范围: {} - {}".format(min_text_length, max_text_length))
print("标签分布（T/A/V）:")
print("  T: 最小值={:.2f}, 最大值={:.2f}, 平均值={:.2f}, 标准差={:.2f}".format(
    label_T_distribution['min'], label_T_distribution['max'], label_T_distribution['mean'], label_T_distribution['std']))
print("  A: 最小值={:.2f}, 最大值={:.2f}, 平均值={:.2f}, 标准差={:.2f}".format(
    label_A_distribution['min'], label_A_distribution['max'], label_A_distribution['mean'], label_A_distribution['std']))
print("  V: 最小值={:.2f}, 最大值={:.2f}, 平均值={:.2f}, 标准差={:.2f}".format(
    label_V_distribution['min'], label_V_distribution['max'], label_V_distribution['mean'], label_V_distribution['std']))
print("数据模式分布:", mode_distribution)