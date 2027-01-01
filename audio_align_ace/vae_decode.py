#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""acestep env 专用: latent.npy -> VAE 解码 -> 48kHz 立体声 wav。

audio_edit env 没有 diffusers(VAE 依赖), 所以 VAE 解码只能放到 acestep env。
特征抽取 + 模型 generate 在 audio_edit env 里产出反量化 latent.npy 后, 调本脚本解码。

用法(acestep env):
    source /home/w-4090/miniconda3/etc/profile.d/conda.sh && conda activate acestep
    cd __PFROOT__/audio_align_ace
    python vae_decode.py --latent X.npy --out Y.wav [--gpu 0] [--notch 250,500]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from vae_fsq import load_vae, decode_chunked, notch_filter, SR  # noqa: E402


def main():
    p = argparse.ArgumentParser(description="latent.npy -> VAE 解码 -> wav")
    p.add_argument("--latent", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--notch", nargs="?", const="250,500", default="250,500",
                   help="陷波去 250/500Hz 载波伪影(逗号分隔, 空串关闭)")
    args = p.parse_args()

    freqs = [float(x) for x in args.notch.split(",") if x.strip()] if args.notch else []

    device = f"cuda:{args.gpu}"
    vae = load_vae(device=device, dtype="float32")

    lat = torch.from_numpy(np.load(args.latent)).float().to(device)  # (T, 64)
    wav = decode_chunked(lat, vae, dtype=torch.float32)              # [2, S] @48k
    if freqs:
        wav = notch_filter(wav, freqs)

    import soundfile as sf
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), wav.T.numpy(), SR)
    print(f"vae_decode 完成: {out} ({wav.shape[-1] / SR:.2f}s)  notch={freqs}")


if __name__ == "__main__":
    main()
