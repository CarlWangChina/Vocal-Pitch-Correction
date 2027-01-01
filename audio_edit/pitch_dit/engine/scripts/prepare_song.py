#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""单首制备（CPU 部分）: 44.1k wav → 48k mono + pyin f0/conf + WORLD 拍平。

输出（--out-dir/<stem>/）:
  ori48k.wav    48k mono f32（训练目标侧音频）
  flat48k.wav   拍平重合成（条件侧音频）
  f0.npy        (T,) float32 @100Hz
  conf.npy      (T,) float32 @100Hz
44.1k→48k 用 scipy resample_poly（160/147 精确比率, p40 无 ffmpeg）。
幂等: 若输出已存在且 --force 未给，跳过。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ENGINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ENGINE / "scripts"))

from make_flat_mel import extract_f0_conf, flatten  # noqa: E402


def resample_poly_44k_to_48k(x: np.ndarray) -> np.ndarray:
    from scipy.signal import resample_poly
    return resample_poly(x.astype(np.float64), 160, 147).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-wav", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    import soundfile as sf
    src = Path(args.in_wav)
    # stem = vocals_3 内相对路径（桶号_子桶_id），防跨桶重名
    try:
        stem = str(src.relative_to("/data/nfs/vocals_3"))
    except ValueError:
        stem = str(src)
    if stem.endswith(".wav"):
        stem = stem[:-4]
    stem = stem.replace("/", "_")
    out = Path(args.out_dir) / stem
    done = out / "conf.npy"
    if done.exists() and not args.force:
        print(f"skip {stem}", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)

    wav, sr = sf.read(src, dtype="float32", always_2d=True)
    mono = wav.mean(axis=1)
    if sr == 44100:
        wav48 = resample_poly_44k_to_48k(mono)
    elif sr == 48000:
        wav48 = mono
    else:
        raise SystemExit(f"{stem}: 不支持的采样率 {sr}")

    f0, conf = extract_f0_conf(wav48, 48000)
    flat, med = flatten(wav48, 48000, f0)

    sf.write(out / "ori48k.wav", wav48, 48000, subtype="FLOAT")
    sf.write(out / "flat48k.wav", flat, 48000, subtype="FLOAT")
    np.save(out / "f0.npy", f0)
    np.save(out / "conf.npy", conf)
    print(f"ok {stem} dur={len(wav48)/48000:.0f}s med_f0={med:.0f} "
          f"voiced={float((f0>0).mean()):.2f}", flush=True)


if __name__ == "__main__":
    main()
