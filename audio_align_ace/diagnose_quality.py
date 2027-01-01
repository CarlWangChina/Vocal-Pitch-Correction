#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""诊断音质: 模型输出 vs FSQ 天花板(ori 的 fsq_codes 反量化 → VAE 解码), 算 SNR。

对比逻辑:
  - 模型输出 = model.generate 预测的 codes -> dequantize -> VAE decode (已有 {sid}.wav)。
  - FSQ 天花板 = ori 真实 fsq_codes[:750] -> dequantize -> VAE decode (本脚本生成 {sid}_ref.wav)。
  - 若模型 == 天花板, 两个 wav 应几乎一致(SNR 高); SNR 低 = 差距来自模型预测误差(继续训/改架构)。
  - 若天花板本身也糊/噪, 说明瓶颈在 VAE/FSQ 表示层(换 VAE)。

用法(训练时 CPU 跑, 不占 GPU):
    python diagnose_quality.py --model-dir <.../13000> --out-dir <.../ref> --device cpu --threads 16
"""
from __future__ import annotations

import os
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from vae_fsq import SR, decode_chunked as vae_decode, fsq_decode, load_scale, load_vae

TEST_IDS = ["181950", "188067", "197644", "200070", "201297", "202501", "203030", "203150"]
CACHE = Path(str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/data/cache")
SCALE = Path(str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/audio_align_ace/fsq_scale.npy")


def snr_db(ref: np.ndarray, est: np.ndarray) -> float:
    ref = ref.astype(np.float64)
    est = est.astype(np.float64)
    n = min(ref.shape[-1], est.shape[-1])
    ref, est = ref[..., :n], est[..., :n]
    sig = float((ref ** 2).sum())
    noise = float(((ref - est) ** 2).sum())
    return 10.0 * np.log10(sig / max(noise, 1e-12))


def main():
    p = argparse.ArgumentParser(description="模型输出 vs FSQ 天花板 音质诊断")
    p.add_argument("--model-dir", required=True, help="含 {sid}.wav 的模型输出目录(如 .../13000)")
    p.add_argument("--out-dir", required=True, help="写 {sid}_ref.wav 的目录")
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--levels", type=int, default=17)
    p.add_argument("--max-frames", type=int, default=750)
    args = p.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)

    model_dir = Path(args.model_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    scale = load_scale(SCALE)
    vae = load_vae(device=args.device, dtype="float32")

    rows = []
    for sid in TEST_IDS:
        with np.load(CACHE / "ori" / f"{sid}.npz", allow_pickle=False) as z:
            codes = z["fsq_codes"][:args.max_frames]
        ref_lat = fsq_decode(torch.from_numpy(codes), scale, args.levels)   # (750,64)
        ref_wav = vae_decode(ref_lat, vae, dtype=torch.float32)             # [2,S] @48k
        sf.write(str(out / f"{sid}_ref.wav"), ref_wav.T.numpy(), SR)

        mwav, _sr = sf.read(str(model_dir / f"{sid}.wav"))   # (S,2)
        mwav = np.asarray(mwav).T                              # (2,S)
        s = snr_db(ref_wav.numpy(), mwav)
        rows.append((sid, s))
        print(f"{sid}: SNR(模型 vs FSQ天花板) = {s:6.2f} dB")

    vals = [r[1] for r in rows]
    print("---")
    print(f"mean {np.mean(vals):.2f} dB | min {np.min(vals):.2f} | max {np.max(vals):.2f}")
    print(f"参考 wav 已写: {out}")


if __name__ == "__main__":
    main()
