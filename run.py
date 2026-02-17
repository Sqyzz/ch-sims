import os
import multiprocessing
import torch



def run_script(script_path):
    print(f"正在运行：{os.path.basename(script_path)}")
    try:
        # 获取脚本所在目录
        script_directory = os.path.dirname(script_path)
        # 改变当前工作目录到脚本所在目录
        os.chdir(script_directory)
        # 执行Python脚本
        with open(script_path, 'r', encoding='utf-8') as f:
            exec(f.read(), globals())
        print(f" {os.path.basename(script_path)} 运行完成。\n")
        # 清空 CUDA 内存
        torch.cuda.empty_cache()
    except Exception as e:
        print(f"运行 {os.path.basename(script_path)} 时出错：{e}\n")

def run_scripts_in_directory(directory):
    # 获取指定目录下的所有文件和文件夹
    files_and_folders = os.listdir(directory)
    # 筛选出当前目录下的Python文件
    python_files = [file for file in files_and_folders if file.endswith('.py')]
    # 按文件名排序，确保顺序执行
    python_files.sort()

    # 创建一个进程池，同时运行两个脚本
    with multiprocessing.Pool(processes=3) as pool:
        # 构造脚本路径列表
        script_paths = [os.path.join(directory, script) for script in python_files]
        # 使用 apply_async 异步运行脚本
        for script_path in script_paths:
            pool.apply_async(run_script, args=(script_path,))
        # 等待所有任务完成
        pool.close()
        pool.join()
        print('Finished')

if __name__ == "__main__":
    # 指定要运行脚本的目录
    directories = [r'G:\ch-sims\ch-simsv2s']
    for directory in directories:
        run_scripts_in_directory(directory)