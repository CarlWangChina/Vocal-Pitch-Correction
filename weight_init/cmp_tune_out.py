#!/usr/bin/env python3
"""对比修音输出 vs 参考的真实音准: crepe 管线 vs hybrid 管线。

两份 result.wav 都已有 (audio_test_11_oct_out 的 __oct_default 用 --octave 1,
audio_test_11_hybrid_out 用 --f0-mode hybrid)。这里统一用 pyin 重提输出 f0,
与参考音频 f0 逐帧比半音误差(只看双方 voiced), 并统计整八度错占比。

用法: python cmp_tune_out.py
"""
import glob
import json
import os
from pathlib import Path

import librosa
import numpy as np

SRC = "/data/nfs/xiaoyu/audio_test_11_input"
NEW = Path("/data/nfs/xiaoyu/audio_test_11_hybrid_out")
OLD = Path("/data/nfs/xiaoyu/audio_test_11_oct_out")


def f0_of(p, hop=160, sr=16000):
    y, _ = librosa.load(str(p), sr=sr, mono=True)
    v, _, _ = librosa.pyin(y, fmin=65.0, fmax=1000.0, sr=sr,
                           frame_length=1024, hop_length=hop)
    return np.nan_to_num(v, nan=0.0).astype(np.float32)


def score(out_f0, ref_f0):
    n = min(len(out_f0), len(ref_f0))
    a, b = out_f0[:n], ref_f0[:n]
    m = (a > 0) & (b > 0)
    if m.sum() < 200:
        return None
    d = 12 * np.log2(a[m] / b[m])
    k = np.rint(d / 12.0)
    oct_wrong = (np.abs(d - 12 * k) <= 3.0) & (np.abs(k) >= 1)
    return {"n": int(m.sum()),
            "median_st": round(float(np.median(np.abs(d))), 2),
            "mean_st": round(float(np.abs(d).mean()), 2),
            "lt2st_pct": round(float((np.abs(d) < 2).mean() * 100), 1),
            "oct_wrong_pct": round(float(oct_wrong.mean() * 100), 2)}


def main():
    rows = []
    for d in sorted(glob.glob(str(NEW / "*__hybrid"))):
        stem = os.path.basename(d).replace("__hybrid", "")
        ref_wav = f"{SRC}/{stem}_ref.m4a"
        if not os.path.exists(ref_wav):
            continue
        f_ref = f0_of(ref_wav)
        new_wav = Path(d) / "result.wav"
        old_wav = OLD / f"{stem}__oct_default" / "result.wav"
        row = {"stem": stem}
        row["new"] = score(f0_of(new_wav), f_ref) if new_wav.exists() else None
        row["old"] = score(f0_of(old_wav), f_ref) if old_wav.exists() else None
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    # 汇总
    for tag in ("old", "new"):
        v = [r[tag] for r in rows if r[tag]]
        if not v:
            continue
        print("MEAN %s: median %.2fst  mean %.2fst  <2st %.1f%%  oct_wrong %.2f%%"
              % (tag, np.mean([x["median_st"] for x in v]),
                 np.mean([x["mean_st"] for x in v]),
                 np.mean([x["lt2st_pct"] for x in v]),
                 np.mean([x["oct_wrong_pct"] for x in v])))
    (NEW / "cmp_pyin.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
