#!/usr/bin/env python3
"""同参数下唯一变量对比: f0-mode=crepe vs f0-mode=hybrid。

两条线都是 --octave 0 --tempo 0 --denoise 1, 只有 f0 提取器不同:
  crepe0 = 纯 crepe (线上现状)
  hybrid = crepe 微曲线 + rmvpe 判整八度(超一个八度才平移)
用 pyin 重提输出 f0, 与参考音频 f0 逐帧比 (只看双方 voiced)。
"""
import glob
import json
import os

import librosa
import numpy as np

SRC = "/data/nfs/xiaoyu/audio_test_11_input"
HYB = "/data/nfs/xiaoyu/audio_test_11_hybrid_out"
CRE = "/data/nfs/xiaoyu/audio_test_11_crepe0_out"


def f0_of(p):
    y, _ = librosa.load(str(p), sr=16000, mono=True)
    v, _, _ = librosa.pyin(y, fmin=65.0, fmax=1000.0, sr=16000,
                           frame_length=1024, hop_length=160)
    return np.nan_to_num(v, nan=0.0).astype(np.float32)


def score(out_f0, ref_f0, user_f0=None):
    n = min(len(out_f0), len(ref_f0))
    a, b = out_f0[:n], ref_f0[:n]
    m = (a > 0) & (b > 0)
    if m.sum() < 200:
        return None
    d = 12 * np.log2(a[m] / b[m])
    k = np.rint(d / 12.0)
    octw = (np.abs(d - 12 * k) <= 3.0) & (np.abs(k) >= 1)
    r = {"n": int(m.sum()),
         "median_st": round(float(np.median(np.abs(d))), 2),
         "mean_st": round(float(np.abs(d).mean()), 2),
         "lt2st_pct": round(float((np.abs(d) < 2).mean() * 100), 1),
         "oct_wrong_pct": round(float(octw.mean() * 100), 2)}
    if user_f0 is not None:
        # 输出相对于用户原始输入的音域偏移(st)
        r["reg_vs_user_st"] = round(
            float(12 * np.log2(np.median(a[a > 0]) / np.median(user_f0[user_f0 > 0]))), 2)
    return r


rows = []
for d in sorted(glob.glob(HYB + "/*__hybrid")):
    stem = os.path.basename(d).replace("__hybrid", "")
    ref = f"{SRC}/{stem}_ref.m4a"
    if not os.path.exists(ref):
        continue
    f_ref, f_usr = f0_of(ref), f0_of(f"{SRC}/{stem}.m4a")
    row = {"stem": stem[:26]}
    row["crepe"] = score(f0_of(f"{CRE}/{stem}__crepe0/result.wav"), f_ref, f_usr)
    row["hybrid"] = score(f0_of(f"{d}/result.wav"), f_ref, f_usr)
    rows.append(row)
    print(json.dumps(row, ensure_ascii=False), flush=True)

print("=" * 78)
for tag in ("crepe", "hybrid"):
    v = [r[tag] for r in rows if r.get(tag)]
    if not v:
        continue
    print("MEAN %-7s median %.2fst  mean %.2fst  <2st %.1f%%  oct_wrong %.2f%%  reg %.2fst"
          % (tag,
             np.mean([x["median_st"] for x in v]),
             np.mean([x["mean_st"] for x in v]),
             np.mean([x["lt2st_pct"] for x in v]),
             np.mean([x["oct_wrong_pct"] for x in v]),
             np.mean([x.get("reg_vs_user_st", 0) for x in v])))
HYB_DIR = os.path.dirname(HYB.rstrip("/")) + "/cmp_crepe_vs_hybrid.json"
open(HYB_DIR, "w").write(json.dumps(rows, ensure_ascii=False, indent=2))
print("saved", HYB_DIR)
