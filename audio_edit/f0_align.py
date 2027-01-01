#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用"扣掉调差后的 f0 走向相关"作为对齐目标, 替代退化的包络目标。

依据(用户说明): 两版歌词相同, user 是故意跑调的演唱 -> 除去整曲调差后,
两版的 f0 走向应当高度相关。包络在停顿多、幅度起伏小的片段上会退化,
f0 走向不会。
"""
import glob
import json
import os
import subprocess
import tempfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

D = Path("/data/nfs/xiaoyu/audio_edit/test_audio/pairs_20261025")
SR = 16000
HZ = 100.0


def dec(p, sr=SR):
    t = tempfile.mktemp(suffix=".wav")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(p), "-vn", "-ac", "1",
                    "-ar", str(sr), "-c:a", "pcm_s16le", t], check=True)
    y, _ = sf.read(t, dtype="float32")
    os.unlink(t)
    return y.astype(np.float32)


def f0semi(y, sr=SR):
    f = librosa.pyin(y, fmin=60, fmax=1200, sr=sr, frame_length=1024,
                     hop_length=int(sr / HZ))[0]
    s = 12 * np.log2(np.maximum(f, 1e-9) / 440.0)
    s[~np.isfinite(f)] = np.nan
    return s


def f0_shape_score(su, sref, a, b):
    """把 ref 的 f0 按 t_ref=a*t_user+b 采样到 user 时间轴, 扣调差后求相关。"""
    t = np.arange(len(su)) / HZ
    idx = (a * t + b) * HZ
    sr_w = np.interp(idx, np.arange(len(sref)), sref, left=np.nan, right=np.nan)
    m = np.isfinite(su) & np.isfinite(sr_w)
    if m.sum() < 300:
        return -2.0, np.nan, int(m.sum())
    d = sr_w[m] - su[m]
    off = np.median(d)
    r = d - off
    if r.std() < 1e-9:
        return -2.0, off, int(m.sum())
    return float(np.corrcoef(su[m] - np.median(su[m]), sr_w[m] - np.median(sr_w[m]))[0, 1]), float(off), int(m.sum())


rep = {}
for u in sorted(D.glob("*.m4a")):
    if "_ref" in u.name:
        continue
    stem = u.name[:-4]
    ref = next(D.glob(f"{stem}__ref*_seg.m4a"))
    su = f0semi(dec(u))
    sref = f0semi(dec(ref))

    base, off0, n0 = f0_shape_score(su, sref, 1.0, 0.0)
    best = (-2.0, 1.0, 0.0, np.nan)
    for a in np.arange(0.80, 1.251, 0.01):
        for b in np.arange(-3.0, 3.01, 0.05):
            s, off, n = f0_shape_score(su, sref, a, b)
            if n < 800:
                continue
            if s > best[0]:
                best = (s, float(a), float(b), off)
    s, a, b, off = best
    rep[stem] = {"f0_shape_base": round(base, 4), "f0_shape_best": round(s, 4),
                 "a": round(a, 4), "b": round(b, 3),
                 "key_offset_semitones": round(float(off), 2)}
    print(f"{stem}: f0走向相关 {base:+.3f} -> {s:+.3f} @ a={a:.2f} b={b:+.2f}s "
          f"调差 {off:+.1f} 半音", flush=True)

(D / "f0_align.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2))
print("完成")
