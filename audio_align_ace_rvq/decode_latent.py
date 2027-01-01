#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把训练/推理产出的反量化 latent [T,64] 用 VAE 解码成 48kHz 立体声 wav。

用于 smoke test 或对 train.py infer_test_samples 存的 {sid}_lat.npy 听感验证,
不依赖 samoye 特征抽取(在 acestep env 即可)。

用法:
    python decode_latent.py --lat xxx_lat.npy --out xxx.wav [--gpu 0]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))            # rvq_codebook 等
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "audio_align_ace"))  # vae_fsq

from vae_fsq import SR, decode_chunked as vae_decode, load_vae, notch_filter  # noqa: E402


def main():
    p = argparse.ArgumentParser(description="latent -> VAE -> wav")
    p.add_argument("--lat", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--device", default=None, help="覆盖设备, 如 'cpu'; 默认 cuda:<gpu>")
    p.add_argument("--threads", type=int, default=0, help="CPU 线程数(0=自动); 训练时 CPU 解码建议 8-16")
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    p.add_argument("--notch", nargs="?", const="250,500", default="",
                   help="陷波去掉 VAE 载波伪影(逗号分隔频率Hz, 默认 250,500); 留空不启用")
    args = p.parse_args()

    notch_freqs = [float(x) for x in args.notch.split(",") if x.strip()] if args.notch else []

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    device = args.device if args.device else f"cuda:{args.gpu}"
    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16
    vae = load_vae(device=device, dtype=args.dtype)

    lat = torch.from_numpy(np.load(args.lat).astype(np.float32)).to(device)  # [T,64]
    print("latent", tuple(lat.shape), "(%.2fs @25Hz)" % (lat.shape[0] / 25.0))

    wav = vae_decode(lat, vae, dtype=dtype)  # [2,S]
    if notch_freqs:
        wav = notch_filter(wav, notch_freqs)
        print("陷波去载波:", ",".join("%.1f" % f for f in notch_freqs), "Hz")

    import soundfile as sf
    sf.write(args.out, wav.T.numpy(), SR)
    print("已写出:", args.out, "(%.2fs)" % (wav.shape[-1] / SR))


if __name__ == "__main__":
    main()
