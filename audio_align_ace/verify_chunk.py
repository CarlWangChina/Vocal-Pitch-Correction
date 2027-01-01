#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""验证分块 encode 与整段 encode 逐帧一致: 60s 段 整段 vs 分块(30s+1s halo) 对比。

用法:
    python verify_chunk.py --src <音频路径> [--gpu 0] [--sec 60]
"""
import argparse

import torch

from vae_fsq import decode_audio_stereo, encode, encode_chunked, load_vae


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--sec", type=float, default=60.0)
    args = p.parse_args()

    vae = load_vae(device=f"cuda:{args.gpu}", dtype="float32")
    wav = decode_audio_stereo(args.src)          # [2, S]
    n = int(args.sec * 48000)
    wav = wav[:, :n]                              # 截取前 sec 秒

    lat_full = encode(wav, vae, torch.float32)                  # 整段
    lat_chunk = encode_chunked(wav, vae, torch.float32,
                               chunk_sec=30.0, halo_sec=1.0)    # 分块

    print("整段 frames:", lat_full.shape, " 分块 frames:", lat_chunk.shape)
    if lat_full.shape[0] != lat_chunk.shape[0]:
        print("!! 帧数不一致")
        m = min(lat_full.shape[0], lat_chunk.shape[0])
        lat_full, lat_chunk = lat_full[:m], lat_chunk[:m]

    d = (lat_full - lat_chunk).abs()
    print(f"max|err| = {d.max().item():.6f}")
    print(f"mean|err| = {d.mean().item():.6f}")
    print(f"lat std = {lat_full.std().item():.4f}")
    print(f"相对误差 = {d.mean().item() / lat_full.std().item():.4%}")

    # 逐帧定位最大误差位置(应落在块边界 halo 内, 内部应几乎为 0)
    per_frame = d.amax(dim=1)
    top = per_frame.argsort(descending=True)[:10]
    print("最大误差帧号:", top.tolist(), "对应时间(s):", [f"{int(i)/25:.1f}" for i in top])


if __name__ == "__main__":
    main()
