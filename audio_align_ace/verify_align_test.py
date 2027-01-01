#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""检验 test_infer_768/test_infer_melf0 的"真实环境"输出是否符合预期。

预期(真实环境测试):
  - 输入: ts 槽 = original(音准来源), ot 槽 = both(节奏+音准同时偏移)。
  - 输出 out.wav 应"节奏不对齐但音准正确":
      * 音准(median voiced f0) 应接近 {ori, timeshift}(音准正确), 远离 {outtune, both}(跑调)。
      * 节奏(能量包络相关) 应接近 {timeshift, both}(节奏偏移), 远离 {ori, outtune}(原节奏)。

用法(audio_edit env, 有 torch+crepe):
    python verify_align_test.py <out_dir> [--stem 181950]
"""
from __future__ import annotations

import os
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

NAMES = ["out", "ori_ref", "timeshift_ref", "both_ref", "outtune_ref"]
SR16 = 16000
SAMOYE = str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/samoye"


def decode16(path: Path) -> np.ndarray:
    p = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path),
                        "-ac", "1", "-ar", str(SR16), "-f", "f32le", "-"],
                       capture_output=True)
    return np.frombuffer(p.stdout, dtype=np.float32)


def load48(path: Path):
    d, sr = sf.read(str(path), dtype="float32")
    mono = d.mean(axis=1) if d.ndim == 2 else d
    return mono, sr


def env_rms(w, sr, hop_s=0.1):
    n = int(sr * hop_s)
    if n <= 0:
        return np.zeros(0)
    L = len(w) // n
    return np.sqrt(np.mean(w[: L * n].reshape(L, n) ** 2, axis=1))


def best_lag_corr(a, b, max_lag_s=1.0, hop_s=0.1):
    """把 b 相对 a 平移 [-max_lag, +max_lag] 秒, 返回最大 Pearson r 与最优 lag(秒)。"""
    max_lag = int(max_lag_s / hop_s)
    best, best_lag = -1.0, 0.0
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            x, y = a[lag:], b[: len(a) - lag] if lag else b
        else:
            x, y = a[:lag], b[-lag:] if lag else b
        n = min(len(x), len(y))
        if n < 10:
            continue
        x, y = x[:n] - x[:n].mean(), y[:n] - y[:n].mean()
        denom = np.linalg.norm(x) * np.linalg.norm(y)
        if denom < 1e-12:
            continue
        r = float((x @ y) / denom)
        if r > best:
            best, best_lag = r, lag * hop_s
    return best, best_lag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--stem", default="181950")
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    d = Path(args.out_dir)
    sys.path.insert(0, SAMOYE)
    import torch
    import crepe

    # ---- 1. 读 48k 参考, 算 RMS/peak ----
    mono = {}
    print("== RMS / peak ==")
    for n in NAMES:
        w, sr = load48(d / f"{args.stem}.{n}.wav")
        mono[n] = w
        print(f"  {n:14s} rms={np.sqrt(np.mean(w**2)):.3f}  peak={np.abs(w).max():.3f}  "
              f"{len(w)/sr:.2f}s")

    # ---- 2. 16k mono 的 crepe f0 -> median voiced ----
    print("== median voiced f0 (Hz) ==")
    f0s = {}
    for n in NAMES:
        w16 = decode16(d / f"{args.stem}.{n}.wav")
        audio = torch.tensor(np.copy(w16))[None]
        with torch.no_grad():
            pitch, _ = crepe.predict(audio, SR16, 320, 50, 1000, "full",
                                     batch_size=512, device=f"cuda:{args.gpu}",
                                     return_periodicity=True)
        pitch = np.nan_to_num(pitch.cpu().numpy().squeeze(), nan=0.0)
        v = pitch[pitch > 0]
        f0s[n] = float(np.median(v)) if len(v) else 0.0
        print(f"  {n:14s} {f0s[n]:8.1f}  (voiced {100*len(v)/max(len(pitch),1):.0f}%)")

    # ---- 3. 能量包络与 out 的 best-lag 相关(节奏) ----
    print("== 能量包络 best-lag 相关 vs out (节奏, 越大越同节奏) ==")
    sr48 = 48000
    e_out = env_rms(mono["out"], sr48)
    for n in NAMES[1:]:
        r, lag = best_lag_corr(e_out, env_rms(mono[n], sr48))
        print(f"  vs {n:14s} r={r:+.3f}  lag={lag:+.2f}s")

    # ---- 4. 一句话结论 ----
    print("\n== 结论提示 ==")
    print("  音准正确组 = ori/timeshift; 跑调组 = outtune/both。")
    print("  节奏偏移组 = timeshift/both; 原节奏组 = ori/outtune。")
    print("  预期: out 的 f0 接近 ori/timeshift, 包络相关接近 timeshift/both。")


if __name__ == "__main__":
    main()
