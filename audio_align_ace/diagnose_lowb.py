#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""低频 B 音定位: 确认模型输出多出的低频谱峰, 并隔离到具体 latent 维。

步骤:
  1. 解码预测 latent(基线) + ori 真实码(FSQ 天花板参考)。
  2. 对比 30-250Hz 谱峰与 40-200Hz 能量占比 —— 看模型是否多出低频峰。
  3. 把死维(预测恒定的维)替换成 gt, 看低音是否消失。
  4. 逐个死维替换, 定位主犯维。

CPU 跑, 不占 GPU。用法:
    python diagnose_lowb.py --step-dir ../test_output/audio_align_ace/50000 --sid 181950
"""
from __future__ import annotations

import os
import argparse
from pathlib import Path

import numpy as np
import torch

from vae_fsq import SR, decode_chunked as vae_decode, fsq_decode, load_scale, load_vae

CACHE = Path(str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/data/cache")
SCALE = Path(str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/audio_align_ace/fsq_scale.npy")
DEAD = [1, 4, 7, 8, 11, 22, 34, 40, 46, 57, 60]


def lowfreq_profile(wav, sr=SR):
    """wav [2,S] -> (30-250Hz 谱峰 Hz, 40-200Hz 能量占比)。"""
    x = np.asarray(wav.mean(axis=0), dtype=np.float64)
    n = len(x)
    win = np.hanning(n)
    X = np.fft.rfft(x * win)
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    power = np.abs(X) ** 2
    band = (freqs >= 30) & (freqs <= 250)
    peak = float(freqs[band][np.argmax(power[band])])
    tot = power.sum() + 1e-18
    low = power[(freqs >= 40) & (freqs <= 200)].sum()
    return peak, low / tot


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--step-dir", required=True)
    p.add_argument("--sid", default="181950")
    p.add_argument("--max-frames", type=int, default=750)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--isolate", action="store_true", help="逐个死维替换(慢, 多 ~11 次解码)")
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    scale = load_scale(SCALE)
    vae = load_vae(device="cpu", dtype="float32")

    step = Path(args.step_dir)
    pred_codes = torch.from_numpy(np.load(step / f"{args.sid}_codes.npy")[: args.max_frames])
    with np.load(CACHE / "ori" / f"{args.sid}.npz", allow_pickle=False) as z:
        gt_codes = torch.from_numpy(z["fsq_codes"][: args.max_frames])
    T = min(pred_codes.shape[0], gt_codes.shape[0])
    pred_codes, gt_codes = pred_codes[:T], gt_codes[:T]

    pred_lat = fsq_decode(pred_codes, scale, 17)
    gt_lat = fsq_decode(gt_codes, scale, 17)

    print(f"[1] 解码基线(预测 {T} 帧) ...", flush=True)
    base_wav = vae_decode(pred_lat, vae, dtype=torch.float32)
    print(f"[2] 解码参考(gt FSQ天花板) ...", flush=True)
    ref_wav = vae_decode(gt_lat, vae, dtype=torch.float32)

    pk_b, frac_b = lowfreq_profile(base_wav)
    pk_r, frac_r = lowfreq_profile(ref_wav)
    print(f"基线(预测): 谱峰 {pk_b:6.1f}Hz, 40-200Hz 能量占比 {frac_b * 100:5.2f}%")
    print(f"参考(gt)  : 谱峰 {pk_r:6.1f}Hz, 40-200Hz 能量占比 {frac_r * 100:5.2f}%")

    print(f"[3] 解码(死维 {DEAD} 全部替换为 gt) ...", flush=True)
    fix_lat = pred_lat.clone()
    fix_lat[:, DEAD] = gt_lat[:, DEAD]
    fix_wav = vae_decode(fix_lat, vae, dtype=torch.float32)
    pk_f, frac_f = lowfreq_profile(fix_wav)
    print(f"死维修复后: 谱峰 {pk_f:6.1f}Hz, 40-200Hz 能量占比 {frac_f * 100:5.2f}%")

    if args.isolate:
        print("[4] 逐个死维替换(定位主犯)...", flush=True)
        for d in DEAD:
            l = pred_lat.clone()
            l[:, d] = gt_lat[:, d]
            w = vae_decode(l, vae, dtype=torch.float32)
            pk, frac = lowfreq_profile(w)
            print(f"  替换 dim {d:>2}: 谱峰 {pk:6.1f}Hz, 40-200Hz 占比 {frac * 100:5.2f}%")


if __name__ == "__main__":
    main()
