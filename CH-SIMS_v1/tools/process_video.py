import os

import pandas as pd
import torchaudio
from torchaudio.transforms import Resample
from torchvision.io import read_video, write_jpeg


def process_video(video_path, output_dir, audio_sample_rate=16000, frame_sample_rate=1):
    """
    处理单个视频文件，提取视频帧和音频。

    参数：
    - video_path: 视频文件路径
    - output_dir: 输出目录
    - audio_sample_rate: 音频采样率，默认为 16000 Hz
    - frame_sample_rate: 视频帧采样率，默认为 1（不采样）
    """
    # 创建输出目录
    #video_output_dir = os.path.join(output_dir, os.path.basename(video_path).split('.')[0])
    video_output_dir = output_dir
    os.makedirs(video_output_dir, exist_ok=True)
    os.makedirs(os.path.join(video_output_dir, "frames"), exist_ok=True)
    os.makedirs(os.path.join(video_output_dir, "audio"), exist_ok=True)

    # 读取视频
    frames, audio, info = read_video(video_path, pts_unit="sec")

    # 保存视频帧
    for idx, frame in enumerate(frames[::frame_sample_rate]):
        frame_path = os.path.join(video_output_dir, "frames", f"frame_{idx:04d}.jpg")
        write_jpeg(frame.permute(2, 0, 1).byte(), frame_path)

    # 调整音频采样率并保存
    resampler = Resample(orig_freq=info["audio_fps"], new_freq=audio_sample_rate)
    audio_resampled = resampler(audio)
    audio_path = os.path.join(video_output_dir, "audio", "audio.wav")
    torchaudio.save(audio_path, audio_resampled, sample_rate=audio_sample_rate)

    print(f"Processed {video_path} -> Frames and audio saved to {video_output_dir}")


def main(dataset_file, video_root_path, output_root_path, audio_sample_rate=16000, frame_sample_rate=1):
    """
    主函数：处理整个数据集。

    参数：
    - dataset_file: 数据集 CSV 文件路径
    - video_root_path: 视频文件根目录
    - output_root_path: 输出根目录
    - audio_sample_rate: 音频采样率
    - frame_sample_rate: 视频帧采样率
    """
    # 读取数据集文件
    column_name = ["video_id","clip_id","text","label","label_T","label_A","label_V","annotation","mode"]
    df = pd.read_csv(dataset_file,skiprows=3045,header=None,names=column_name,dtype={"video_id": str, "clip_id": str})

    # 遍历每一行，处理视频
    for idx, row in df.iterrows():
        video_id = row["video_id"]
        clip_id = row["clip_id"]
        video_path = os.path.join(video_root_path, video_id, f"{clip_id}.mp4")
        output_dir = os.path.join(output_root_path, video_id, clip_id)

        if os.path.exists(video_path):
            print(f"processing ",video_path)
            process_video(video_path, output_dir, audio_sample_rate, frame_sample_rate)
            break
        else:
            print(f"Video not found: {video_path}")

    print("Processing complete!")


if __name__ == "__main__":
    # 数据集文件路径
    dataset_file = "../meta.csv"
    # 视频文件根目录
    video_root_path = "../Raw"
    # 输出根目录
    output_root_path = "../Processed"

    # 音频采样率和视频帧采样率
    audio_sample_rate = 16000
    frame_sample_rate = 10  # 每隔几帧采样一次

    main(dataset_file, video_root_path, output_root_path, audio_sample_rate, frame_sample_rate)