#!/usr/bin/env python3
"""核对: hybrid f0 有没有把用户自己的音域挪走。

对每条素材比三者的 f0 中位数(只看 voiced):
  user 原始输入 / old(crepe+octave) 输出 / new(hybrid) 输出
若 new 相对 user 的中位差 ≈ old 相对 user 的中位差 -> 音域未被改动
若 new 相对 user 差了一整个八度 -> 说明 hybrid 把用户 f0 平移了(需警惕)
"""
import glob
import json
import os
from pathlib import Path

import librosa
import numpy as np

SRC = "/data/nfs/xiaoyu/audio_test_11_input"
NEW = "/data/nfs/xiaoyu/audio_test_11_hybrid_out"
OLD = "/data/nfs/xiaoyu/audio_test_11_oct_out"


def med_st(p):
    y, _ = librosa.load(str(p), sr=16000, mono=True)
    v, _, _ = librosa.pyin(y, fmin=65.0, fmax=1000.0, sr=16000,
                           frame_length=1024, hop_length=160)
    v = v[~np.isnan(v)]
    return float(np.median(v)) if len(v) > 100 else None


rows = []
for d in sorted(glob.glob(NEW + "/*__hybrid")):
    stem = os.path.basename(d).replace("__hybrid", "")
    u = med_st(f"{SRC}/{stem}.m4a")
    n = med_st(Path(d) / "result.wav") if os.path.exists(str(Path(d) / "result.wav")) else None
    o = med_st(f"{OLD}/{stem}__oct_default/result.wav")
    if not (u and n and o):
        continue
    row = {"stem": stem[:24],
           "user_hz": round(u, 1), "old_hz": round(o, 1), "new_hz": round(n, 1),
           "old_vs_user_st": round(12 * np.log2(o / u), 2),
           "new_vs_user_st": round(12 * np.log2(n / u), 2)}
    rows.append(row)
    print(json.dumps(row, ensure_ascii=False), flush=True)

if rows:
    print("MEAN old_vs_user %.2fst  new_vs_user %.2fst"
          % (np.mean([r["old_vs_user_st"] for r in rows]),
             np.mean([r["new_vs_user_st"] for r in rows])))
