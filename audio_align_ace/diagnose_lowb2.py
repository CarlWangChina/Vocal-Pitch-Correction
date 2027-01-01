#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""低频 B 音定位 v2: 精细谱差分, 找模型输出里多出来的窄峰(纯音)。

对比基线(预测) vs 参考(gt FSQ天花板) 的功率谱, 列出 30-1000Hz 内
"基线显著高于参考"的窄峰(纯音嫌疑), 直接给出频率。

CPU 跑。用法:
    python diagnose_lowb2.py --step-dir ../test_output/audio_align_ace/50000 --sid 181950
"""
from __future__ import annotations

import os
import argparse
from pathlib import Path

import numpy as np
import scipy.signal as sig
import torch

from vae_fsq import SR, decode_chunked as vae_decode, fsq_decode, load_scale, load_vae

CACHE = Path(str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/data/cache")
SCALE = Path(str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/audio_align_ace/fsq_scale.npy")


def welch_db(wav, sr=SR, nperseg=16384):
    x = np.asarray(wav.mean(axis=0), dtype=np.float64)
    f, Pxx = sig.welch(x, fs=sr, nperseg=nperseg, window="hann")
    return f, Pxx  # Pxx 平均功率谱密度


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--step-dir", required=True)
    p.add_argument("--sid", default="181950")
    p.add_argument("--max-frames", type=int, default=750)
    p.add_argument("--threads", type=int, default=16)
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    scale = load_scale(SCALE)
    vae = load_vae(device="cpu", dtype="float32")
    step = Path(args.step_dir)

    pred_codes = torch.from_numpy(np.load(step / f"{args.sid}_codes.npy")[: args.max_frames])
    with np.load(CACHE / "ori" / f"{args.sid}.npz", allow_pickle=False) as z:
        gt_codes = torch.from_numpy(z["fsq_codes"][: args.max_frames])
    T = min(pred_codes.shape[0], gt_codes.shape[0])
    pred_lat = fsq_decode(pred_codes[:T], scale, 17)
    gt_lat = fsq_decode(gt_codes[:T], scale, 17)

    print("解码基线/参考 ...", flush=True)
    base_wav = vae_decode(pred_lat, vae, dtype=torch.float32)
    ref_wav = vae_decode(gt_lat, vae, dtype=torch.float32)

    f, Pb = welch_db(base_wav)
    _, Pr = welch_db(ref_wav)

    # 找基线显著高于参考的窄峰: baseline > ref * 3 且是局部最大
    band = (f >= 30) & (f <= 1000)
    ratio = np.where(Pr > 0, Pb / (Pr + 1e-12), 1.0)
    # 窄峰: 局部最大, 比邻域显著高
    peaks, props = sig.find_peaks(Pb[band], prominence=np.median(Pb[band]))
    fb = f[band]
    rows = []
    for i in peaks:
        fr = fb[i]
        if ratio[band][i] > 3.0:
            rows.append((fr, Pb[band][i], Pr[band][i], ratio[band][i]))
    rows.sort(key=lambda r: -r[1])
    print(f"\n基线显著高于参考的窄峰(纯音嫌疑, 30-1000Hz), 共 {len(rows)} 个:")
    print(f"{'频率Hz':>8} {'基线dB':>8} {'参考dB':>8} {'比值':>6}")
    for fr, pb, pr, rt in rows[:15]:
        print(f"{fr:8.1f} {10*np.log10(pb+1e-12):8.1f} {10*np.log10(pr+1e-12):8.1f} {rt:6.1f}x")

    # 也列出基线最强的几个峰(不论比值), 看主峰在哪
    top = np.argsort(Pb[band])[-8:][::-1]
    print("\n基线最强 8 个峰(30-1000Hz):")
    for i in top:
        fr = fb[i]
        print(f"  {fr:7.1f}Hz  基线 {10*np.log10(Pb[band][i]+1e-12):6.1f}dB  参考 {10*np.log10(Pr[band][i]+1e-12):6.1f}dB  比值 {ratio[band][i]:.1f}x")

    # 40-200Hz 总能量对比
    lo = (f >= 40) & (f <= 200)
    print(f"\n40-200Hz 总能量: 基线 {Pb[lo].sum():.3e}  参考 {Pr[lo].sum():.3e}  (比值 {Pb[lo].sum()/Pr[lo].sum():.2f})")


if __name__ == "__main__":
    main()
