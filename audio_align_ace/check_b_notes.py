#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""对准 B 音各八度量能量: 模型输出 vs gt 参考, 找 B 在哪几个八度异常。

对 dump_wav.py 已存出的 wav 做全长度高分辨率 FFT(分辨率 ~0.03Hz),
报告 B0-B6 各音(±1Hz)的能量 + 整体最强峰。
"""
from __future__ import annotations

import numpy as np
import soundfile as sf

B_NOTES = [("B0", 30.87), ("B1", 61.74), ("B2", 123.47), ("B3", 246.94),
           ("B4", 493.88), ("B5", 987.77), ("B6", 1975.53)]


def load(path):
    x, sr = sf.read(path)
    return x.mean(axis=1).astype(np.float64), sr


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="/tmp/lb_188067")
    args = p.parse_args()

    xm, sr = load(f"{args.base}_model.wav")
    xr, sr2 = load(f"{args.base}_ref.wav")
    n = min(len(xm), len(xr))
    xm, xr = xm[:n], xr[:n]

    Xm = np.abs(np.fft.rfft(xm * np.hanning(n))) ** 2
    Xr = np.abs(np.fft.rfft(xr * np.hanning(n))) ** 2
    freqs = np.fft.rfftfreq(n, 1 / sr)

    print(f"{'音名':>4} {'频率Hz':>8} {'模型dB':>8} {'参考dB':>8} {'差(dB)':>8}")
    for nm, b in B_NOTES:
        sel = (freqs >= b - 1.0) & (freqs <= b + 1.0)
        em = Xm[sel].sum()
        er = Xr[sel].sum()
        print(f"{nm:>4} {b:8.2f} {10*np.log10(em+1e-12):8.1f} {10*np.log10(er+1e-12):8.1f} "
              f"{10*np.log10((em+1e-12)/(er+1e-12)):8.1f}")

    # 模型最强 15 峰(排除 0Hz/直流)
    band = freqs >= 25
    top = np.argsort(Xm[band])[-15:][::-1]
    print("\n模型输出最强 15 峰(25Hz 以上):")
    for i in top:
        fr = freqs[band][i]
        print(f"  {fr:8.1f}Hz  {10*np.log10(Xm[band][i]+1e-12):6.1f}dB")

    # 参考最强 15 峰
    top = np.argsort(Xr[band])[-15:][::-1]
    print("参考最强 15 峰(25Hz 以上):")
    for i in top:
        fr = freqs[band][i]
        print(f"  {fr:8.1f}Hz  {10*np.log10(Xr[band][i]+1e-12):6.1f}dB")


if __name__ == "__main__":
    main()
