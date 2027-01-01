#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""独立复算 SNR：对 audio_outtune_noise 的产物，与源 audio_outtune 相减求残差能量。

不信任清单里记的 snr_db_target —— 直接从 m4a 解码（两次 AAC 编码会引入额外误差，
所以实测值应略低于目标值，差值量级即 AAC 编码噪声）。
"""
import os
import subprocess, sys, glob, os, csv
import numpy as np

SR = 44100
SRC_DIR = str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/data/audio_outtune"
NOISE_DIR = str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/data/audio_outtune_noise"


def dec(path):
    p = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", path,
                        "-vn", "-f", "f32le", "-acodec", "pcm_f32le",
                        "-ar", str(SR), "-ac", "2", "-"],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode != 0:
        raise RuntimeError(p.stderr.decode()[-300:])
    return np.frombuffer(p.stdout, dtype="<f4").reshape(-1, 2).astype(np.float64)


def snr_db(sig, res):
    rs, rr = np.sqrt((sig ** 2).mean()), np.sqrt((res ** 2).mean())
    return 20 * np.log10(rs / (rr + 1e-15)), rs, rr


out_dir = sys.argv[1] if len(sys.argv) > 1 else NOISE_DIR
limit = int(sys.argv[2]) if len(sys.argv) > 2 else 0

man = {}
mp = os.path.join(out_dir, "snr_manifest.csv")
if os.path.exists(mp):
    with open(mp) as f:
        for r in csv.DictReader(f):
            man[r["id"]] = float(r["snr_db_target"])

files = sorted(glob.glob(os.path.join(out_dir, "*.m4a")))
if limit:
    files = files[:limit]
if not files:
    print(f"{out_dir} 下没有 m4a"); sys.exit(1)

print(f"{'id':>8} {'目标SNR':>8} {'实测SNR':>8} {'差':>6} {'源RMS':>8} {'残差RMS':>9} {'峰值':>7}")
rows = []
for f in files:
    i = os.path.basename(f)[:-4]
    src = os.path.join(SRC_DIR, i + ".m4a")
    if not os.path.exists(src):
        print(f"{i:>8}  源文件缺失，跳过"); continue
    a, b = dec(f), dec(src)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    s, rs, rr = snr_db(b, a - b)
    tgt = man.get(i)
    peak = float(np.abs(a).max())
    delta = f"{s - tgt:.2f}" if tgt is not None else "-"
    print(f"{i:>8} {tgt if tgt is not None else float('nan'):8.2f} {s:8.2f} {delta:>6} "
          f"{rs:8.4f} {rr:9.5f} {peak:7.3f}")
    if tgt is not None:
        rows.append(s - tgt)

if rows:
    d = np.array(rows)
    print(f"\n目标 - 实测 偏差: 中位 {np.median(d):.2f} dB, 范围 [{d.min():.2f}, {d.max():.2f}]")
    print("偏差接近 0 = 混音正确；略偏大 = AAC 二次编码噪声（预期），属正常。")
