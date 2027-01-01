#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RVQ 码本往返测试: 音频 -> VAE latent -> RVQ 码 -> 反量化 latent -> VAE -> 音频。

验证码本对真实音频的重构保真度(不是 transformer 模型, 只测 VAE+RVQ 编解码路径)。
报两层 SNR:
  - latent 层: RVQ 反量化 latent vs 原始 latent(应 ≈ 码本训练时报告的 34.67dB)
  - wav 层:   最终解码音频 vs 原音频

用法(acestep env, 跑在空闲的物理 GPU 0; 训练占用 1-7):
    python rvq_roundtrip.py --ids 181950,188067,197644 --gpu 0 --out /tmp/rvq_rt
    python rvq_roundtrip.py --src /path/to/a.wav --gpu 0
"""
import os
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ACE_DIR = str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/audio_align_ace"
sys.path.insert(0, ACE_DIR)
sys.path.insert(0, str(Path(__file__).resolve().parent))

from vae_fsq import SR, decode_audio_stereo, decode_chunked, encode_chunked, load_vae  # noqa: E402
from rvq_codebook import load_codebook, rvq_decode, rvq_encode  # noqa: E402


def snr_db(x, y):
    sig = x.pow(2).sum().item()
    err = (x - y).pow(2).sum().item()
    return 10.0 * np.log10(sig / max(err, 1e-12))


def load_audio_from_id(cache_dir, sid):
    with np.load(cache_dir / "ori" / f"{sid}.npz", allow_pickle=False) as z:
        m = z["meta"]
        meta = m.item() if getattr(m, "ndim", 1) == 0 else str(m)
        src = json.loads(meta)["src"]
    return decode_audio_stereo(src)


def run_one(sid, wav, vae, codebook, device, out_dir, max_sec):
    if max_sec > 0:
        wav = wav[:, : int(max_sec * SR)]
    print(f"\n== {sid}: {wav.shape[-1] / SR:.1f}s ==")

    lat = encode_chunked(wav, vae, torch.float32)                      # [T,64]
    codes = rvq_encode(lat, codebook)                                  # (Q,T) int16
    lat_rec = rvq_decode(torch.from_numpy(codes).to(device), codebook)  # [T,64]
    lat_snr = snr_db(lat, lat_rec)

    wav_vae = decode_chunked(lat, vae, torch.float32)                  # VAE-only 基线(不量化)
    wav_rec = decode_chunked(lat_rec, vae, torch.float32)              # [2,S]
    n = min(wav.shape[-1], wav_vae.shape[-1], wav_rec.shape[-1])
    wav_snr = snr_db(wav[:, :n], wav_rec[:, :n])
    vae_snr = snr_db(wav[:, :n], wav_vae[:, :n])

    import soundfile as sf
    sf.write(out_dir / f"{sid}_rvq_rt.wav", wav_rec[:, :n].T.cpu().numpy(), SR)
    sf.write(out_dir / f"{sid}_vae_only.wav", wav_vae[:, :n].T.cpu().numpy(), SR)
    sf.write(out_dir / f"{sid}_ori.wav", wav[:, :n].T.cpu().numpy(), SR)

    print(f"  latent {lat.shape[0]} 帧, Q={codes.shape[0]}, V={codebook.shape[1]}")
    print(f"  latent RVQ 往返 SNR = {lat_snr:.2f} dB")
    print(f"  wav    VAE-only(基线) = {vae_snr:.2f} dB")
    print(f"  wav    RVQ  往返 SNR = {wav_snr:.2f} dB")
    return lat_snr, wav_snr, vae_snr


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ids", default=None, help="逗号分隔歌曲 id(读 cache/ori/<id>.npz 的 src)")
    p.add_argument("--src", default=None, help="直接给音频文件路径")
    p.add_argument("--cache-dir", default=str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/data/cache")
    p.add_argument("--codebook",
                   default=str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/audio_align_ace_rvq/rvq_codebook.npy")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--out", default="/tmp/rvq_rt")
    p.add_argument("--max-sec", type=float, default=0, help="只测前 N 秒(0=整首)")
    args = p.parse_args()

    device = f"cuda:{args.gpu}"
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    vae = load_vae(device=device, dtype="float32")
    codebook = load_codebook(args.codebook, device=device)
    print(f"码本 {args.codebook}: shape {tuple(codebook.shape)}")

    if args.src:
        targets = [(Path(args.src).stem, decode_audio_stereo(args.src))]
    elif args.ids:
        ids = [s.strip() for s in args.ids.split(",") if s.strip()]
        targets = [(sid, load_audio_from_id(Path(args.cache_dir), sid)) for sid in ids]
    else:
        raise SystemExit("给 --ids 或 --src")

    lats, wavs, vaes = [], [], []
    for sid, wav in targets:
        ls, ws, vs = run_one(sid, wav, vae, codebook, device, out_dir, args.max_sec)
        lats.append(ls)
        wavs.append(ws)
        vaes.append(vs)

    if len(targets) > 1:
        print("\n== 汇总 ==")
        for (sid, _), ls, ws, vs in zip(targets, lats, wavs, vaes):
            print(f"  {sid}: latent {ls:.2f} dB | wav VAE {vs:.2f} / RVQ {ws:.2f} dB")
        print(f"  平均: latent {np.mean(lats):.2f} dB | wav VAE {np.mean(vaes):.2f} / RVQ {np.mean(wavs):.2f} dB")


if __name__ == "__main__":
    main()
