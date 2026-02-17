import pandas as pd


def oversample_neutral_samples(input_csv_path):
    """
    从输入的CSV文件中加载数据，复制中性样本两份，并将结果保存到新的CSV文件中。

    参数:
    input_csv_path (str): 输入的原始数据文件路径。
    output_csv_path (str): 输出的处理后数据文件路径。

    返回:
    pd.DataFrame: 处理过后的数据。
    """
    # 加载原始数据
    data = pd.read_csv(input_csv_path, dtype={'video_id': str, 'clip_id': str, 'annotation': str})

    # 输出原始数据的标签分布
    print("原始数据的标签分布：")
    print(data['annotation'].value_counts())

    # 提取中性样本
    neutral_samples = data[data['annotation'] == 'Neutral']

    # 复制中性样本两份
    neutral_samples_duplicated = pd.concat([neutral_samples, neutral_samples], ignore_index=True)

    # 输出复制后的中性样本分布
    print("\n复制后的中性样本分布：")
    print(neutral_samples_duplicated['annotation'].value_counts())

    # 合并原始数据和复制后的中性样本
    merged_data = pd.concat([data, neutral_samples_duplicated], ignore_index=True)

    # 输出合并后的数据的标签分布
    print("\n合并后的数据的标签分布：")
    print(merged_data['annotation'].value_counts())

    # 保存新的数据集
    #merged_data.to_csv(output_csv_path, index=False)

    return merged_data