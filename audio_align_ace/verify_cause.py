#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""验证因果: 250Hz(B3)纯音是否由死维引起。

解码 3 个版本, 各自量 250Hz 能量:
  - model   : 模型预测 latent(含死维)
  - ref     : gt 真实码(FSQ 天花板)
  - dead_fix: 把 11 个死维替换回 gt 真实值(其余维仍用预测)
若 dead_fix 的 250Hz 能量大幅回落 -> 死维就是 250Hz 纯音的直接原因。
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


def tone_energy(wav, f0=250.0, half=2.0, sr=SR):
    x = np.asarray(wav.mean(axis=0), dtype=np.float64)
    X = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / sr)
    sel = (f >= f0 - half) & (f <= f0 + half)
    return X[sel].sum()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--step-dir", required=True)
    p.add_argument("--sid", default="188067")
    p.add_argument("--max-frames", type=int, default=750)
    p.add_argument("--threads", type=int, default=16)
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    scale = load_scale(SCALE)
    vae = load_vae(device="cpu", dtype="float32")
    step = Path(args.step_dir)

    pred = torch.from_numpy(np.load(step / f"{args.sid}_codes.npy")[: args.max_frames])
    with np.load(CACHE / "ori" / f"{args.sid}.npz", allow_pickle=False) as z:
        gt = torch.from_numpy(z["fsq_codes"][: args.max_frames])
    T = min(pred.shape[0], gt.shape[0])
    pred_lat = fsq_decode(pred[:T], scale, 17)
    gt_lat = fsq_decode(gt[:T], scale, 17)
    fix_lat = pred_lat.clone()
    fix_lat[:, DEAD] = gt_lat[:, DEAD]

    for name, lat in [("model", pred_lat), ("ref", gt_lat), ("dead_fix", fix_lat)]:
        print(f"解码 {name} ...", flush=True)
        wav = vae_decode(lat, vae, dtype=torch.float32)
        e250 = tone_energy(wav)
        e500 = tone_energy(wav, 500.0)
        e1000 = tone_energy(wav, 1000.0)
        print(f"  {name:>9}: 250Hz={10*np.log10(e250+1e-12):6.1f}dB  "
              f"500Hz={10*np.log10(e500+1e-12):6.1f}dB  1000Hz={10*np.log10(e1000+1e-12):6.1f}dB")


if __name__ == "__main__":
    main()
