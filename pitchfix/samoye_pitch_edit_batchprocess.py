import os,sys
import subprocess
import re

project_root = "/data/code/PythonProjects/DiffPitcher/outputs/52首diffpitch修音高歌曲音频"
for filename_dir in os.listdir(project_root): # 遍历目录中的所有文件
    path = os.path.join(project_root, filename_dir)
    # 是目录
    if os.path.isdir(path):
        print(path)
        ref_path_ori = None
        user_path_ori = None
        for filename in os.listdir(path):
            if filename.endswith("原唱干声.m4a"):
                # print(filename)
                ref_path_ori = os.path.join(path, filename)
            if filename.endswith("用户演唱干声.m4a"):
                print(filename)
                user_path_ori = os.path.join(path, filename)
            if filename.endswith("用户演唱干声.mp3"):
                print(filename)
                user_path_ori = os.path.join(path, filename)
        print("ref_path:", ref_path_ori)
        print("user_path:", user_path_ori)
        if ref_path_ori is not None and user_path_ori is not None:
            # 文件名格式 683076桥边姑娘588分 开头为songid
            re_match = re.match(r"(\d+)", filename_dir)
            if re_match is None:
                print("无法从文件夹名中提取songid，跳过:", filename_dir)
                continue
            songid = re_match.group(1)
            print("songid:", songid)
            ref_path_wav = ref_path_ori.replace(".m4a", ".wav")
            user_path_wav = user_path_ori.replace(".m4a", ".wav")
            output_path = os.path.join("/data/code/PythonProjects/DiffPitcher/outputs/52首diffpitch修音高歌曲音频_f0替换修音/audio/",
                                              filename_dir + "-修音-无dtw.mp3")
            if os.path.exists(output_path):
                print("已存在，跳过:", output_path)
                continue
            # 转换格式为wav
            if not os.path.exists(ref_path_wav):
                subprocess.run(["ffmpeg", "-i", ref_path_ori, ref_path_wav])
            if not os.path.exists(user_path_wav):
                subprocess.run(["ffmpeg", "-i", user_path_ori, user_path_wav])

            subprocess.run([
                "python", "pitchfix/samoye_pitch_edit.py", "f0-replace",
                "--ref", ref_path_wav,
                "--wav", user_path_wav,
                "--out", os.path.join(path, filename_dir + "-修音-无dtw.wav"),
                "--use-f0-compare",
                "--L1optimize",
                "--available-note-ratio", "0.8",
                "--time-shift", "segmatch", 
                # "--use-dtw-match"
            ])

            subprocess.run(["ffmpeg",
                                "-i", os.path.join(path, filename_dir + "-修音-无dtw.wav"),
                                output_path
                                ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)

