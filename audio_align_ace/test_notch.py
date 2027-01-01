#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""验证 notch_filter: 读已解码的模型 wav, 量 250/500/750/1000Hz 陷波前后能量。"""
import numpy as np
import soundfile as sf
import torch

from vae_fsq import SR, notch_filter


def tone_db(wav, f0, half=2.0):
    x = np.asarray(wav.mean(axis=0), dtype=np.float64)
    X = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / SR)
    sel = (f >= f0 - half) & (f <= f0 + half)
    return 10 * np.log10(X[sel].sum() + 1e-12)


wav, sr = sf.read("/tmp/lb_188067_model.wav")
wav_t = torch.from_numpy(wav.T).float()
print("陷波前:", flush=True)
for f0 in (250, 500, 750, 1000):
    print(f"  {f0:5d}Hz: {tone_db(wav_t, f0):6.1f}dB", flush=True)

out = notch_filter(wav_t, (250.0, 500.0))
print("陷波后 (250,500):", flush=True)
for f0 in (250, 500, 750, 1000):
    print(f"  {f0:5d}Hz: {tone_db(out, f0):6.1f}dB", flush=True)

sf.write("/tmp/lb_188067_notch.wav", out.numpy().T, SR)
print("saved /tmp/lb_188067_notch.wav")
