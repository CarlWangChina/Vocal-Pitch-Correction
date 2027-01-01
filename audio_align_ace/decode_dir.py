#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 test_output/audio_align_ace/<step>/ 里的 latent(或 codes)批量解码成 48kHz 立体声 wav。

train.py 的 infer_test_samples 在每个 step 目录下存 `{sid}_lat.npy`(已反量化 latent, float32 [T,64])
和 `{sid}_codes.npy`(FSQ 码, uint8 [T,64])。本脚本把整个目录一次性转成音频, 全程 CPU,
训练照跑不受影响(建议 --threads 8-16)。

用法:
    python decode_dir.py --dir 17000                     # 短名, 相对 test_output/audio_align_ace
    python decode_dir.py --dir /path/to/step_16000       # 完整路径
    python decode_dir.py --dir 17000 --source codes      # 用 codes + fsq_decode 重算 latent
    python decode_dir.py --dir 17000 --out /tmp/wav --threads 16

默认输出到 <dir>/wav/。
"""
from __future__ import annotations

import os
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from vae_fsq import SR, decode_chunked as vae_decode, fsq_decode, load_scale, load_vae, notch_filter

BASE = Path(str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/test_output/audio_align_ace")
DEFAULT_SCALE = Path(str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/audio_align_ace/fsq_scale.npy")


def resolve_dir(raw: str) -> Path:
    p = Path(raw)
    if p.is_dir():
        return p
    if (BASE / raw).is_dir():
        return BASE / raw
    raise SystemExit(f"目录不存在: {raw} (也试过 {BASE / raw})")


def main():
    p = argparse.ArgumentParser(description="批量 latent/codes -> VAE -> wav (CPU)")
    p.add_argument("--dir", required=True, help="目录: 短名(相对 test_output/audio_align_ace)或完整路径")
    p.add_argument("--out", default=None, help="输出目录, 默认 <dir>/wav")
    p.add_argument("--source", default="lat", choices=["lat", "codes"],
                   help="lat=读 *_lat.npy(已反量化); codes=读 *_codes.npy + fsq_decode")
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=16, help="CPU 线程数(0=自动)")
    p.add_argument("--scale", default=str(DEFAULT_SCALE), help="codes 模式用的 fsq_scale.npy")
    p.add_argument("--levels", type=int, default=17, help="codes 模式用的 FSQ 级数")
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    p.add_argument("--notch", nargs="?", const="250,500", default="",
                   help="陷波去掉 VAE 载波伪影(逗号分隔频率Hz, 默认 250,500); 留空不启用")
    args = p.parse_args()

    notch_freqs = [float(x) for x in args.notch.split(",") if x.strip()] if args.notch else []

    if args.threads > 0:
        torch.set_num_threads(args.threads)

    src_dir = resolve_dir(args.dir)
    out_dir = Path(args.out) if args.out else (src_dir / "wav")
    out_dir.mkdir(parents=True, exist_ok=True)

    suffix = "_lat.npy" if args.source == "lat" else "_codes.npy"
    files = sorted(src_dir.glob(f"*{suffix}"))
    if not files:
        raise SystemExit(f"{src_dir} 下没有 *{suffix} 文件 (source={args.source})")

    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16
    vae = load_vae(device=args.device, dtype=args.dtype)

    scale = None
    if args.source == "codes":
        scale = load_scale(args.scale)

    print(f"[decode_dir] dir={src_dir} source={args.source} n={len(files)} "
          f"device={args.device} threads={args.threads} -> {out_dir}")

    done, skipped = 0, 0
    for f in files:
        sid = f.name[: -len(suffix)]
        wav_path = out_dir / f"{sid}.wav"
        if wav_path.exists():
            skipped += 1
            continue
        try:
            arr = np.load(f)
            if args.source == "codes":
                lat = fsq_decode(torch.from_numpy(arr), scale, args.levels)
            else:
                lat = torch.from_numpy(arr.astype(np.float32))
            wav = vae_decode(lat, vae, dtype=dtype)          # [2,S] @48k
            if notch_freqs:
                wav = notch_filter(wav, notch_freqs)
            sf.write(str(wav_path), wav.T.numpy(), SR)
            done += 1
            print(f"{sid}: {lat.shape[0]} 帧 (%.2fs) -> {wav_path.name}" % (wav.shape[-1] / SR))
        except Exception as e:  # noqa: BLE001
            print(f"{sid}: 失败 {e}")

    print(f"[decode_dir] 完成 {done}/{len(files)} (跳过已存在 {skipped}), 输出 {out_dir}")


if __name__ == "__main__":
    main()
