#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""warp 合成上界实验: 把 timeshift 的 latent 用 DTW 真值对齐 warp 回 ori, 测 SNR + 250Hz drone。

回答: 如果模型只学"时间对齐"(而非 64 维 latent 生成), 上界能到多少、会不会有 drone。

流程:
  1. VAE encode timeshift 前 sec 秒 -> lat_ts;  encode ori 前 sec 秒 -> lat_ori
  2. banded DTW(lat_ts, lat_ori) -> 对齐路径 (ori 帧 -> timeshift 帧)
  3. 沿路径 warp lat_ts -> lat_warped (相当于"完美重对齐的 timeshift")
  4. 指标:
     - latent SNR: warped vs ori(上界) + 未warp的原始 timeshift vs ori(基线)
     - VAE 自身 roundtrip SNR(码本地板)
     - 解码后音频: warped vs ori 的 SNR, 以及 250Hz 能量(应≈参考 ~55dB, 无 drone)
"""
from __future__ import annotations

import os
import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.distance import cdist

from vae_fsq import SR, decode_audio_stereo, decode_chunked, encode_chunked, load_vae

ORI_DIR = Path(str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/data/audio_ori")
TS_DIR = Path(str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/data/audio_timeshift")


def banded_dtw(lat_a, lat_b, band=60):
    """lat_a[ts帧] 对齐 lat_b[ori帧], 返回 (P,2) 路径 path[:,0]=ts帧, path[:,1]=ori帧。"""
    T, N = lat_a.shape[0], lat_b.shape[0]
    C = cdist(lat_a, lat_b).astype(np.float64)  # [T, N]
    INF = 1e18
    D = np.full((T, N), INF)
    back = np.zeros((T, N), dtype=np.int8)
    D[0, 0] = C[0, 0]
    for i in range(T):
        lo = max(0, i - band)
        hi = min(N - 1, i + band)
        for j in range(lo, hi + 1):
            if i == 0 and j == 0:
                continue
            best, b = INF, 0
            if i > 0 and j > 0 and D[i - 1, j - 1] < best:
                best, b = D[i - 1, j - 1], 0
            if i > 0 and D[i - 1, j] < best:
                best, b = D[i - 1, j], 1
            if j > 0 and D[i, j - 1] < best:
                best, b = D[i, j - 1], 2
            D[i, j] = C[i, j] + best
            back[i, j] = b
    i, j = T - 1, N - 1
    path = [(i, j)]
    while i > 0 or j > 0:
        b = int(back[i, j])
        if b == 0:
            i -= 1
            j -= 1
        elif b == 1:
            i -= 1
        else:
            j -= 1
        path.append((i, j))
    path.reverse()
    return np.array(path)


def path_to_warp(path, n_ori):
    """path[:,0]=ts帧, path[:,1]=ori帧 -> warp[ori帧] = 对应的 ts 帧(多值取均值)。"""
    warp = np.zeros(n_ori)
    for j in range(n_ori):
        warp[j] = path[path[:, 1] == j, 0].mean()
    return warp


def latent_snr(lat_pred, lat_ori):
    num = (lat_ori.float() ** 2).sum().item()
    den = ((lat_pred.float() - lat_ori.float()) ** 2).sum().item()
    return 10 * np.log10(num / (den + 1e-12))


def audio_snr(wav_pred, wav_ori):
    p, o = wav_pred.float(), wav_ori.float()
    n = min(p.shape[-1], o.shape[-1])
    p, o = p[:, :n], o[:, :n]
    num = (o ** 2).sum().item()
    den = ((p - o) ** 2).sum().item()
    return 10 * np.log10(num / (den + 1e-12))


def tone_db(wav, f0, half=2.0):
    x = np.asarray(wav.mean(axis=0), dtype=np.float64)
    X = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / SR)
    sel = (f >= f0 - half) & (f <= f0 + half)
    return 10 * np.log10(X[sel].sum() + 1e-12)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sid", default="188067")
    p.add_argument("--sec", type=float, default=40.0)
    p.add_argument("--band", type=int, default=60)
    p.add_argument("--threads", type=int, default=16)
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    vae = load_vae(device="cpu", dtype="float32")

    print("解码音频 ...", flush=True)
    wav_ts = decode_audio_stereo(TS_DIR / f"{args.sid}.m4a")
    wav_ori = decode_audio_stereo(ORI_DIR / f"{args.sid}.m4a")
    n = int(args.sec * SR)
    wav_ts = wav_ts[:, :n]
    wav_ori = wav_ori[:, :n]

    print("VAE encode timeshift/ori ...", flush=True)
    lat_ts = encode_chunked(wav_ts, vae)
    lat_ori = encode_chunked(wav_ori, vae)
    T = min(lat_ts.shape[0], lat_ori.shape[0])
    lat_ts, lat_ori = lat_ts[:T], lat_ori[:T]
    print(f"latent: ts {tuple(lat_ts.shape)}  ori {tuple(lat_ori.shape)}", flush=True)

    print(f"DTW (band={args.band}) ...", flush=True)
    path = banded_dtw(lat_ts.numpy(), lat_ori.numpy(), band=args.band)
    warp = path_to_warp(path, T)
    idx = torch.from_numpy(np.round(warp).astype(np.int64).clip(0, T - 1))
    lat_warped = lat_ts[idx]

    print("\n=== latent SNR (越高越好) ===")
    print(f"raw timeshift (未warp) vs ori : {latent_snr(lat_ts, lat_ori):6.2f} dB")
    print(f"warped timeshift (DTW上界)    : {latent_snr(lat_warped, lat_ori):6.2f} dB")

    print("\n解码 ...", flush=True)
    wav_ori_d = decode_chunked(lat_ori, vae)
    wav_warped_d = decode_chunked(lat_warped, vae)

    print("\n=== 音频 SNR ===")
    print(f"VAE roundtrip 地板 (ori->lat->ori): {audio_snr(wav_ori_d, wav_ori):6.2f} dB")
    print(f"warped timeshift vs ori 音频      : {audio_snr(wav_warped_d, wav_ori_d):6.2f} dB")

    print("\n=== 250Hz drone (参考≈55dB, 生成式模型≈80dB) ===")
    print(f"warped timeshift: 250Hz={tone_db(wav_warped_d):.1f}dB  500Hz={tone_db(wav_warped_d, 500):.1f}dB")
    print(f"ori 参考        : 250Hz={tone_db(wav_ori_d):.1f}dB  500Hz={tone_db(wav_ori_d, 500):.1f}dB")

    import soundfile as sf
    sf.write(f"/tmp/warp_{args.sid}.wav", wav_warped_d.T.numpy(), SR)
    sf.write(f"/tmp/ori_{args.sid}.wav", wav_ori_d.T.numpy(), SR)
    print(f"\nsaved /tmp/warp_{args.sid}.wav, /tmp/ori_{args.sid}.wav")


if __name__ == "__main__":
    main()
