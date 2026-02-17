import pandas as pd

# 读取数据集
def load_dataset(file_path):
    try:
        data = pd.read_csv(file_path)
        print("数据集加载成功！")
        return data
    except FileNotFoundError:
        print(f"文件 {file_path} 未找到，请检查路径是否正确。")
        return None
    except Exception as e:
        print(f"加载数据集时发生错误：{e}")
        return None

# 基本统计描述
def describe_dataset(data):
    if data is None:
        return

    print("\n数据集基本统计描述：")
    print(f"数据集总行数：{len(data)}")
    print(f"数据集列名：{data.columns.tolist()}")

    print("\n情感标签分布：")
    label_counts = data['annotation'].value_counts()
    print(label_counts)

    print('\n数据集分布')
    label_counts = data['mode'].value_counts()
    print(label_counts)

    print("\n文本内容长度统计：")
    data['text_length'] = data['text'].apply(len)
    print(data['text_length'].describe())

# 主函数
def main():
    file_path = '../meta.csv'  # 替换为你的 CSV 文件路径
    data = load_dataset(file_path)
    if data is not None:
        describe_dataset(data)

if __name__ == "__main__":
    main()