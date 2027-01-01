#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""低频 B 音定位 v3: 语音门控频谱 + 谐波串检测。

B 在多个八度同时出现 = 谐波串(基频 + 2x/3x/4x...)。本脚本:
  1. 用参考(gt)能量做 VAD, 只取"有人声"的帧。
  2. 对语音帧算基线(模型) vs 参考(gt) 的功率谱。
  3. 找"基线 >> 参考"的窄峰, 并自动搜谐波串(基频 f0 处 1x/2x/3x 都显著高于参考)。

CPU 跑。用法:
    python diagnose_lowb3.py --step-dir ../test_output/audio_align_ace/50000 --sid 181950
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
B_NOTES = [30.87, 61.74, 123.47, 246.94, 493.88, 987.77, 1975.53]  # B0..B6


def voice_spectrum(wav, ref_wav, sr=SR, frame=0.02, thr=0.15):
    """用 ref 能量做 VAD, 返回 (freq, P_voice, P_ref_voice)。"""
    mono = np.asarray(wav.mean(axis=0), dtype=np.float64)
    rmono = np.asarray(ref_wav.mean(axis=0), dtype=np.float64)
    fl = int(sr * frame)
    n = len(rmono) // fl
    env = np.array([np.sqrt((rmono[i * fl:(i + 1) * fl] ** 2).mean()) for i in range(n)])
    mask = env > (env.max() * thr)
    nvoice = int(mask.sum())
    b_voice = np.concatenate([mono[i * fl:(i + 1) * fl] for i in range(n) if mask[i]])
    r_voice = np.concatenate([rmono[i * fl:(i + 1) * fl] for i in range(n) if mask[i]])
    f, Pb = sig.welch(b_voice, fs=sr, nperseg=16384, window="hann")
    _, Pr = sig.welch(r_voice, fs=sr, nperseg=16384, window="hann")
    return f, Pb, Pr, nvoice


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

    f, Pb, Pr, nvoice = voice_spectrum(base_wav, ref_wav)
    print(f"VAD 语音帧: {nvoice} 帧 ({nvoice * 0.02:.1f}s), 语音门控谱分析...")

    ratio = Pb / (Pr + 1e-12)
    band = (f >= 25) & (f <= 1500)

    # 1) 窄峰(基线显著高于参考)
    peaks, _ = sig.find_peaks(Pb[band], prominence=np.median(Pb[band]) * 0.5)
    fb = f[band]
    strong = [(fb[i], ratio[band][i], Pb[band][i], Pr[band][i]) for i in peaks if ratio[band][i] > 2.0]
    strong.sort(key=lambda r: -r[2])
    print(f"\n语音段内 基线>>参考 的窄峰(ratio>2, 25-1500Hz), 共 {len(strong)}:")
    print(f"{'频率Hz':>8} {'基线dB':>8} {'参考dB':>8} {'比值':>6}  {'≈B音'}")
    for fr, rt, pb, pr in strong[:25]:
        note = min(B_NOTES, key=lambda b: abs(b - fr))
        nm = f"B{int(np.log2(note / 30.87) + 0.5)}" if abs(note - fr) < 4 else ""
        print(f"{fr:8.1f} {10*np.log10(pb+1e-12):8.1f} {10*np.log10(pr+1e-12):8.1f} {rt:6.1f}x  {nm}")

    # 2) 谐波串检测: 找 f0 使得 1x/2x/3x/4x 都显著高于参考
    print("\n谐波串检测(基频 f0 处 1x/2x/3x/4x 均 ratio>2):")
    cands = []
    for f0 in np.arange(25, 400, 0.5):
        harms = []
        for k in (1, 2, 3, 4):
            fr = f0 * k
            if fr > 1500:
                break
            i = np.argmin(np.abs(f - fr))
            if abs(f[i] - fr) > 2:
                harms.append(0.0)
            else:
                harms.append(ratio[i])
        if len(harms) >= 3 and harms[0] > 2 and harms[1] > 2 and harms[2] > 2:
            cands.append((f0, sum(harms), harms))
    cands.sort(key=lambda c: -c[1])
    for f0, sc, harms in cands[:8]:
        note = min(B_NOTES, key=lambda b: abs(b - f0))
        nm = f"(≈B{int(np.log2(note / 30.87) + 0.5)})" if abs(note - f0) < 4 else ""
        print(f"  f0={f0:6.1f}Hz {nm}  谐波比值 {['%.1f' % h for h in harms]}")


if __name__ == "__main__":
    main()
