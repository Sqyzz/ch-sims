import subprocess
import shlex
import sys
from concurrent.futures import ThreadPoolExecutor

# 目标 Python 文件路径
target_script = "clip+whisper+bert_weight.py"

# 参数列表，每次运行传入不同的参数
args_list = [
    "--param1 video",
    "--param1 audio",
    "--param1 text",
    # 添加更多参数组合
]

# 定义一个函数来运行子程序
def run_script(args):
    print(f"Running {target_script} with arguments: {args}")
    command = f"python {target_script} {args}"
    command_list = shlex.split(command)
    result = subprocess.run(command_list, stdout=sys.stdout, stderr=sys.stderr)
    if result.returncode == 0:
        print("Success!")
    else:
        print("Error!")

# 使用 ThreadPoolExecutor 同时运行两个程序
with ThreadPoolExecutor(max_workers=2) as executor:
    # 提交任务到线程池
    futures = [executor.submit(run_script, args) for args in args_list]

    # 等待所有任务完成
    for future in futures:
        future.result()  # 确保任务完成