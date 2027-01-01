#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""诊断4: 输出旋律是否被"修乱"——轮廓相关性 + 跳变率 + 目标曲线自身质量。

对 tune_out_11 每首:
  - 逐帧 100Hz 曲线: user(rmvpe) / target / out(rmvpe of result)
  - 跳变率: |Δlog2f0| > 3 st 的帧占比（在双方 voiced 的连续段上）
  - 轮廓相关: 双 voiced 帧上, 去均值 log2 f0 的 Pearson 相关
  - target 的 voiced 掩码 vs fastyin 用户 voiced（训练时 mask 的来源）
"""
import json, sys
from pathlib import Path
import numpy as np
import soundfile as sf

ENGINE = Path("/data/nfs/xiaoyu/audio_edit/pitch_dit/engine")
sys.path.insert(0, str(ENGINE / "scripts")); sys.path.insert(0, str(ENGINE))
sys.path.insert(0, "/data/nfs/xiaoyu/audio_edit/audio_align_ace")
sys.path.insert(0, "/data/code/PythonProjects/pitchfix/weight_init")

import torch
torch.cuda.set_device(0)
dev = "cuda:0"
import tune_pipeline as tp
import make_flat_mel as mfm

OUT = Path("/data/nfs/xiaoyu/audio_edit/pitch_dit/tune_out_11")
res = {}
for d in sorted(OUT.iterdir()):
    if not d.is_dir() or not (d / "metrics.json").exists():
        continue
    name = d.name
    m = json.loads((d / "metrics.json").read_text())
    fu = np.load(d / "f0_user_rmvpe.npy").astype(np.float64)
    ft = np.load(d / "f0_target.npy").astype(np.float64)
    fout = tp.rmvpe_100(d / "result.wav", dev).astype(np.float64)
    x, sr = sf.read(str(d / "work/target_input.wav"), dtype="float32", always_2d=True)
    f0f, cf = mfm.extract_f0_conf(x.mean(1), sr)
    n = min(len(fu), len(ft), len(fout), len(f0f))
    u, t, o = fu[:n], ft[:n], fout[:n]
    fy = np.asarray(f0f[:n], dtype=np.float64)

    def jumps(f):
        lf = np.where(f > 0, np.log2(np.maximum(f, 1e-6)), np.nan)
        dl = np.abs(np.diff(lf)) * 12
        ok = np.isfinite(dl)
        return {"jump3_frac": round(float((dl[ok] > 3).mean()), 4),
                "jump5_frac": round(float((dl[ok] > 5).mean()), 4),
                "median_step_st": round(float(np.nanmedian(dl)), 3)}

    def corr(a, b):
        msk = (a > 0) & (b > 0)
        if msk.sum() < 50:
            return None
        la = np.log2(a[msk]); lb = np.log2(b[msk])
        if la.std() < 1e-6 or lb.std() < 1e-6:
            return None
        return round(float(np.corrcoef(la, lb)[0, 1]), 3)

    def corr_after_oct(a, b):
        """去掉整八度差后（k 由中位差 round）的轮廓相关"""
        msk = (a > 0) & (b > 0)
        if msk.sum() < 50:
            return None
        la = np.log2(a[msk]); lb = np.log2(b[msk])
        k = np.round(np.median(la - lb) * 12 / 12)
        lb = lb + k
        if la.std() < 1e-6 or lb.std() < 1e-6:
            return None
        return round(float(np.corrcoef(la, lb)[0, 1]), 3)

    row = {"k": m["octave_adapt"]["k"],
           "voiced": {"user": round(float((u > 0).mean()), 3),
                      "target": round(float((t > 0).mean()), 3),
                      "out": round(float((o > 0).mean()), 3),
                      "fastyin": round(float((fy > 0).mean()), 3)},
           "jumps": {"user": jumps(u), "target": jumps(t), "out": jumps(o)},
           "contour_corr": {"out_vs_target": corr(o, t), "out_vs_user": corr(o, u),
                            "target_vs_user": corr(t, u)},
           "contour_corr_octfold": {"out_vs_target": corr_after_oct(o, t),
                                    "out_vs_user": corr_after_oct(o, u),
                                    "target_vs_user": corr_after_oct(t, u)},
           "mask_mismatch": {
               "target_voiced_not_fastyin": int(((t > 0) & (fy <= 0)).sum()),
               "fastyin_voiced_not_target": int(((fy > 0) & (t <= 0)).sum()),
               "frames": int(n)}}
    res[name] = row
    print(name, json.dumps(row, ensure_ascii=False), flush=True)

(OUT / "diag4_melody.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
print("WROTE", OUT / "diag4_melody.json")
