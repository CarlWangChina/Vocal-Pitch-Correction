#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""验证 250Hz drone 是 decoder 对 off-manifold latent 的退化外推。

给 VAE decoder 喂不同"偏离流形"程度的 latent, 看 250Hz 什么时候出现:
  real             = encode(ori)                    -> on-manifold(参考, 无 drone)
  real + 噪声       = 每维高斯噪声(相对 scale 若干倍) -> 轻微 off-manifold(模拟分类误差)
  random N(0,1)     = 完全 off-manifold
  real + 时间平滑   = 5 帧均值(模拟 _code_embed_sum 模糊/低方差)
"""
import os
import numpy as np
import torch

from vae_fsq import SR, decode_audio_stereo, decode_chunked, encode_chunked, load_scale, load_vae

ORI = str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/data/audio_ori/188067.m4a"
SCALE = str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/audio_align_ace/fsq_scale.npy"


def tone_db(wav, f0=250.0, half=2.0):
    x = np.asarray(wav.mean(axis=0), dtype=np.float64)
    X = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / SR)
    sel = (f >= f0 - half) & (f <= f0 + half)
    return 10 * np.log10(X[sel].sum() + 1e-12)


def total_db(wav):
    x = np.asarray(wav.mean(axis=0), dtype=np.float64)
    return 10 * np.log10((x ** 2).mean() + 1e-12)


def main():
    torch.set_num_threads(16)
    vae = load_vae(device="cpu", dtype="float32")
    scale = load_scale(SCALE)  # [64]

    wav = decode_audio_stereo(ORI)[:, : int(8 * SR)]
    lat = encode_chunked(wav, vae)  # [T,64]

    def show(name, lat_):
        w = decode_chunked(lat_, vae)
        print(f"{name:30s} 总能量 {total_db(w):6.1f}dB  250Hz={tone_db(w):6.1f}dB  "
              f"500Hz={tone_db(w, 500):6.1f}dB", flush=True)

    show("real (on-manifold)", lat)

    for sf in (1 / 32, 1 / 16, 1 / 8, 1 / 4):
        g = torch.Generator().manual_seed(0)
        noise = torch.randn_like(lat, generator=g) * (scale[None, :] * sf)
        show(f"real + 噪声 σ={sf}×scale", lat + noise)

    g = torch.Generator().manual_seed(0)
    rand = torch.randn_like(lat, generator=g) * scale[None, :]
    show("random N(0,1)×scale", rand)

    sm = torch.nn.functional.avg_pool1d(lat.T.unsqueeze(0), kernel_size=5, stride=1, padding=2)[0].T
    show("real + 5帧时间平滑", sm)


if __name__ == "__main__":
    main()
