#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""acestep env 专用: 音频文件 -> ACE-Step VAE latent + RVQ 码。

audio_edit env 没有 diffusers(VAE 依赖), 所以 RVQ 编码放到 acestep env。
test_infer_rvq.py 在 audio_edit env 里抽特征, 先调本脚本编两路输入的码(RVQ 模型的
encoder 输入需要 codes_ts/codes_ot), 再 generate; 最后 shell 到 vae_decode.py 解码。

窗口: --start-sec/--max-seconds 在 48kHz 时间轴上裁(与 16kHz 特征侧的裁剪秒数一一
对应), 保证码和特征从同一秒开始、同长。

用法(acestep env):
    python rvq_encode_cli.py --audio X.m4a --out-lat X.lat.npy --out-codes X.codes.npy \
        [--start-sec 1.2] [--max-seconds 30] [--gpu 0]
"""
from __future__ import annotations

import os
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "audio_align_ace"))  # vae_fsq.py

from vae_fsq import SR, decode_audio_stereo, encode_chunked, load_vae  # noqa: E402
from rvq_codebook import load_codebook, rvq_encode  # noqa: E402


def main():
    p = argparse.ArgumentParser(description="音频 -> VAE latent + RVQ 码(acestep env)")
    p.add_argument("--audio", required=True)
    p.add_argument("--out-lat", required=True)
    p.add_argument("--out-codes", required=True)
    p.add_argument("--start-sec", type=float, default=0.0, help="起点秒(裁前面的空白)")
    p.add_argument("--max-seconds", type=float, default=0.0, help="长度秒; 0=到结尾")
    p.add_argument("--codebook",
                   default=str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/audio_align_ace_rvq/rvq_codebook.npy")
    p.add_argument("--gpu", type=int, default=0)
    args = p.parse_args()

    device = f"cuda:{args.gpu}"
    wav = decode_audio_stereo(args.audio)                     # [2,S] @48k
    a = int(args.start_sec * SR)
    if args.max_seconds > 0:
        wav = wav[:, a: a + int(args.max_seconds * SR)]
    elif a > 0:
        wav = wav[:, a:]

    vae = load_vae(device=device, dtype="float32")
    lat = encode_chunked(wav, vae, torch.float32)             # [T,64]
    cb = load_codebook(args.codebook, device=device)
    codes = rvq_encode(lat, cb)                               # (Q,T) int16

    np.save(args.out_lat, lat.cpu().numpy().astype(np.float32))
    np.save(args.out_codes, codes)
    print(f"rvq_encode_cli 完成: lat {tuple(lat.shape)} codes {tuple(codes.shape)} "
          f"-> {args.out_lat}")


if __name__ == "__main__":
    main()
