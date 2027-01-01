#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""批量 f0 提取 (crepe, 20ms hop -> 10ms), 供 audio_make_outtune.py 找稳定音高片段用。

audio_make_outtune.py 需要每首歌一个 f0 csv(data/audio_f0/<id>.csv, 帧间隔 10ms),
用来把整首歌切成"音符段"再逐段变调。这里用 samoye 里 vendored 的 crepe, 逻辑等价于
samoye/pitch/inference.py 的 compute_f0_sing + save_csv_pitch, 但两点不同:

  - 解码用 ffmpeg(数据集是 m4a, soundfile/librosa 读不了 AAC);
  - crepe 模型由 crepe.core.infer 缓存(首次加载后常驻), 单进程循环处理、不反复加载。

多卡: 和 audio_convert.sh 一样, 每进程 `CUDA_VISIBLE_DEVICES=$i` + `--gpu 0 --shard $i`。

用法:
  python audio_make_f0.py --limit 5                         # 只算前 5 个新的, 测试
  python audio_make_f0.py --shard 0 --num-shards 8 --gpu 0  # 配合 CUDA_VISIBLE_DEVICES
"""

import argparse
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

log = logging.getLogger("audio_make_f0")

AUDIO_EXTS = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac", ".wma"}

# 把 samoye 目录加进 sys.path, 才能 import 它 vendored 的 crepe
SAMOYE_DIR = os.environ.get("SAMOYE_DIR", str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/samoye")
if SAMOYE_DIR not in sys.path:
    sys.path.insert(0, SAMOYE_DIR)

import crepe  # noqa: E402


def decode_audio_16k(src, ffmpeg="ffmpeg"):
    """ffmpeg 解码成 16k 单声道 float32(走管道), 替代 librosa.load(读不了 m4a)。"""
    cmd = [ffmpeg, "-v", "error", "-i", str(src), "-vn",
           "-ac", "1", "-ar", "16000", "-f", "f32le", "-acodec", "pcm_f32le", "-"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg 解码失败({src}): {proc.stderr.decode(errors='replace')[-400:]}")
    wav = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    if wav.size == 0:
        raise RuntimeError(f"解码结果为空: {src}")
    return np.clip(wav, -1.0, 1.0)


def compute_f0_sing(wav16, device):
    """等价于 samoye/pitch/inference.py::compute_f0_sing, 但输入是 16k 波形数组。

    crepe.predict 内部的 infer() 会把模型缓存在 infer.model 上, 首次加载后复用,
    所以这里循环调用不会反复加载模型。
    """
    audio = torch.tensor(np.copy(wav16))[None]
    audio = audio + torch.randn_like(audio) * 0.001
    pitch = crepe.predict(audio, 16000, hop_length=320, fmin=50, fmax=1000,
                          model="full", batch_size=512, device=device,
                          return_periodicity=False)
    pitch = np.repeat(pitch, 2, -1)  # 320 -> 160 * 2
    pitch = crepe.filter.mean(pitch, 5)
    return pitch.squeeze(0)


def save_csv_pitch(pitch, path):
    """格式同 samoye/pitch/inference.py::save_csv_pitch, 帧间隔固定 10ms。"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for i in range(len(pitch)):
            t = i * 10
            minute = t // 60000
            seconds = (t - minute * 60000) // 1000
            millisecond = t % 1000
            f.write(f"{minute}m {seconds}s {millisecond:3d},{int(pitch[i])}\n")


def list_audio_files(directory):
    out = {}
    for p in sorted(Path(directory).iterdir()):
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
            out.setdefault(p.stem, p)
    return out


def main():
    p = argparse.ArgumentParser(description="批量 f0 提取 (crepe)")
    p.add_argument("--ori-dir", type=str,
                   default=str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/data/audio_ori")
    p.add_argument("--f0-dir", type=str,
                   default=str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/data/audio_f0")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--limit", type=int, default=None, help="最多新算 N 个(测试用)")
    p.add_argument("--skip-existing", action="store_true", default=True)
    p.add_argument("--no-skip-existing", dest="skip_existing", action="store_false")
    p.add_argument("--ffmpeg", type=str, default="ffmpeg")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")

    ori_dir = Path(args.ori_dir)
    f0_dir = Path(args.f0_dir)
    f0_dir.mkdir(parents=True, exist_ok=True)

    file_map = list_audio_files(ori_dir)
    if not file_map:
        raise RuntimeError(f"{ori_dir} 下没有音频")
    ids = sorted(file_map)
    if args.num_shards > 1:
        if not (0 <= args.shard < args.num_shards):
            raise RuntimeError(f"--shard {args.shard} 必须在 [0, {args.num_shards}) 内")
        ids = ids[args.shard::args.num_shards]

    device = f"cuda:{args.gpu}"

    done = skipped = failed = 0
    t0 = time.time()
    for k, sid in enumerate(ids):
        if args.limit and (done + failed) >= args.limit:
            break
        out = f0_dir / f"{sid}.csv"
        if args.skip_existing and out.exists():
            skipped += 1
            continue
        try:
            wav16 = decode_audio_16k(file_map[sid], args.ffmpeg)
            pitch = compute_f0_sing(wav16, device)
            save_csv_pitch(pitch, out)
            done += 1
        except Exception as e:  # noqa: BLE001
            failed += 1
            log.warning("%s 失败: %s", sid, e)
        if (k + 1) % 20 == 0:
            el = time.time() - t0
            rate = (done + skipped + failed) / el if el > 0 else 0
            log.info("[%d/%d] 完成 %d 跳过 %d 失败 %d | %.1f/s", k + 1, len(ids),
                     done, skipped, failed, rate)

    log.info("结束: 完成 %d, 跳过 %d, 失败 %d (shard %d/%d)",
             done, skipped, failed, args.shard, args.num_shards)


if __name__ == "__main__":
    main()
