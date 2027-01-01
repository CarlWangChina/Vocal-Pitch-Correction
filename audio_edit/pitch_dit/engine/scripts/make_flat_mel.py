#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""f0/conf 提取 + WORLD 拍平 f0 重合成（训练数据制备）。

音高源定为 **librosa.pyin**（16k 重采样后 100Hz 网格, fmin=65/fmax=1100）:
  - p40 实测（2026-11-16, 197644 响段 10s）: pyin voiced 92%、拍平后 std 1.69Hz;
    dio voiced 87%、拍平后 std 6.2Hz（不合格）。conf 直接用 pyin 的 voiced 概率。
  - WORLD (cheaptrick/d4c/synthesize) 只负责谱分析 + 换 f0 重合成，不再抽 f0。
拍平惯例: voiced 帧的 f0 全部置换为该句中位数（"平的"），unvoiced 保持 0
（WORLD 对 0 帧跳过激励，等效清音）—— 保留气声/擦音，与 diffpitch 的 f0*0 不同。

输出: <stem>_flat.wav(48k) + <stem>_f0.npy(100Hz) + <stem>_conf.npy(100Hz)
下游: flat wav → preencode_latent → flat_latent; f0/conf → f0_features.f0_pack
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pyworld as pw
import soundfile as sf
import librosa
from fastyin import fastyin as _fastyin

FMIN, FMAX = 65.0, 1100.0


def extract_f0_conf(wav: np.ndarray, sr: int, f0_hz: int = 100):
    """1D float32 wav -> (f0, conf) @100Hz.

    主路径 fastyin（向量化 YIN, ~0.5s/30s vs librosa.pyin 105s, 拍平重抽
    std 2.3Hz 过 <5Hz 门）; conf = voiced 指示（该 librosa 版 vprob 损坏勿用）。
    """
    x16 = (librosa.resample(wav.astype(np.float32), orig_sr=sr, target_sr=16000)
           if sr != 16000 else wav.astype(np.float32))
    f0, conf, _ = _fastyin(x16)
    return f0, conf


def flatten(wav: np.ndarray, sr: int, f0: np.ndarray):
    """按 extract_f0_conf 的 f0 拍平重合成。返回 (flat_wav_1d_f32, median_f0)。

    单一音高源: pyin f0 对齐到 WORLD 10ms 帧网格后喂 cheaptrick/d4c。
    """
    x64 = wav.astype(np.float64)
    hop = sr // 100
    _t_f0, t = pw.dio(x64, sr, frame_period=hop / sr * 1000)  # 只取帧网格 t
    n = min(len(t), len(f0))
    f0_w = np.zeros(len(t), dtype=np.float64)
    f0_w[:n] = f0[:n]
    sp = pw.cheaptrick(x64, f0_w, t, sr)
    ap = pw.d4c(x64, f0_w, t, sr)
    voiced = f0_w > 0
    med = float(np.median(f0_w[voiced])) if voiced.any() else 0.0
    f0_flat = np.where(voiced, med, 0.0)
    flat = pw.synthesize(f0_flat, sp, ap, sr, frame_period=hop / sr * 1000)
    return flat.astype(np.float32)[: len(wav)], med


def envelope_cosine(wav: np.ndarray, flat: np.ndarray, sr: int) -> float:
    """WORLD log 谱包络余弦（voiced 帧）—— 拍平后包络保持的正确判据。

    不用 mel 余弦: 拍平把谐波搬位置，mel 幅度谱必然大幅变化（p40 实测 0.73），
    与包络是否保持无关。
    """
    hop = sr // 100
    a = wav.astype(np.float64)[: len(flat)]
    b = flat.astype(np.float64)[: len(wav)]
    f0a, t = pw.dio(a, sr, frame_period=hop / sr * 1000)
    f0a = pw.stonemask(a, f0a, t, sr)
    sp_a = pw.cheaptrick(a, f0a, t, sr)
    f0b_, t2 = pw.dio(b, sr, frame_period=hop / sr * 1000)
    f0b_ = pw.stonemask(b, f0b_, t2, sr)
    sp_b = pw.cheaptrick(b, f0b_, t2, sr)
    n = min(len(t), len(t2))
    v = (f0a[:n] > 0) & (f0b_[:n] > 0)
    if v.sum() < 10:
        return 0.0
    l1 = np.log(sp_a[:n][v] + 1e-12)
    l2 = np.log(sp_b[:n][v] + 1e-12)
    cos = np.sum(l1 * l2, 1) / (np.linalg.norm(l1, axis=1) * np.linalg.norm(l2, axis=1) + 1e-9)
    return float(np.mean(cos))


def pick_loud(x: np.ndarray, sr: int, seconds: float) -> np.ndarray:
    """取 RMS 最高的 seconds 秒窗（防静音/前奏开头让指标假失败）。"""
    L = int(seconds * sr)
    if len(x) <= L:
        return x
    rms = np.sqrt(np.convolve(x.astype(np.float64) ** 2,
                              np.ones(sr) / sr, mode="same"))
    i0 = int(np.argmax(rms))
    s = max(0, min(i0 - L // 2, len(x) - L))
    return x[s:s + L]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="48k mono wav")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--stem", required=True)
    ap.add_argument("--loud-window", action="store_true", default=False,
                    help="只处理 RMS 最高的 30s 窗（制备时可选）")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    wav, sr = sf.read(args.inp, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    assert sr == 48000, f"需要 48k，得到 {sr}"
    if args.loud_window:
        wav = pick_loud(wav, sr, 30.0)

    f0, conf = extract_f0_conf(wav, sr)
    flat, med = flatten(wav, sr, f0)

    sf.write(out / f"{args.stem}_flat.wav", flat, sr)
    np.save(out / f"{args.stem}_f0.npy", f0)
    np.save(out / f"{args.stem}_conf.npy", conf)
    print(f"ok stem={args.stem} med_f0={med:.1f} voiced={float((f0>0).mean()):.2f}")


if __name__ == "__main__":
    main()
