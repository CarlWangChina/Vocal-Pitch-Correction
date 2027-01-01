#!/usr/bin/env python3
"""核对三路合成输出的实际 f0: 输出用 pyin 重新提, 逐帧比。

判据
  crepe vs hybrid  应该只在 switched 段不同, 差值接近整八度
  rmvpe vs hybrid  应该整体贴近(hybrid 只拨八度层级, 保留 crepe 微曲线)

用法: python verify_synth.py <dir> <stem> [stem ...]
"""
import json
import sys
from pathlib import Path

import librosa
import numpy as np


def f0_of(p, hop=160, sr=16000):
    y, _ = librosa.load(str(p), sr=sr, mono=True)
    v, _, _ = librosa.pyin(y, fmin=65.0, fmax=1000.0, sr=sr,
                           frame_length=1024, hop_length=hop)
    return np.nan_to_num(v, nan=0.0).astype(np.float32)


def cmp(a, b, tag):
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    m = (a > 0) & (b > 0)
    if m.sum() < 100:
        return f"  {tag}: voiced 太少 ({int(m.sum())})"
    d = 12 * np.log2(a[m] / b[m])
    k = np.rint(d / 12.0)
    oct_diff = (np.abs(d - 12 * k) <= 3.0) & (np.abs(k) >= 1)
    return ("  %-14s voiced=%6d  median=%6.2fst  mean|d|=%5.2fst  "
            "整八度差=%5.2f%%" % (tag, int(m.sum()), float(np.median(d)),
                                  float(np.abs(d).mean()), 100 * oct_diff.mean()))


d = Path(sys.argv[1])
for stem in sys.argv[2:]:
    print("==", stem)
    st = json.loads((d / f"{stem}__f0stats.json").read_text())
    print("   switched_ratio %.4f (%d/%d 帧)" % (
        st["switched_ratio"], st["switched_frames"], st["voiced_frames"]))
    f = {v: f0_of(d / f"{stem}__{v}.wav") for v in ("crepe", "rmvpe", "hybrid")}
    print(cmp(f["hybrid"], f["crepe"], "hybrid-crepe"))
    print(cmp(f["hybrid"], f["rmvpe"], "hybrid-rmvpe"))
    print(cmp(f["crepe"], f["rmvpe"], "crepe-rmvpe"))
