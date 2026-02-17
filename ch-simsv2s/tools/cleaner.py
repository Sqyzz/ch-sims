import os

def delete_dot_files(directory):
    """
    删除指定目录及其子目录下所有以._开头的文件
    :param directory: 指定的目录路径
    """
    # 遍历目录及其子目录
    for root, dirs, files in os.walk(directory):
        for file in files:
            # 检查文件名是否以._开头
            if file.startswith("._"):
                file_path = os.path.join(root, file)
                try:
                    os.remove(file_path)
                    print(f"已删除文件: {file_path}")
                except Exception as e:
                    print(f"删除文件 {file_path} 时出错: {e}")

if __name__ == "__main__":
    # 指定要清理的目录
    target_directory = './'
    if os.path.exists(target_directory) and os.path.isdir(target_directory):
        delete_dot_files(target_directory)
        print("清理完成！")
    else:
        print("指定的路径不存在或不是一个目录，请检查后重新输入！")