#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""巡检 11 首 test 素材: rmvpe f0 + ts_map_refined 下 用户↔参考 的音高关系。
输出 survey.json: 每首的 user/ref 中位 f0、最佳整八度平移 k、平移前后配对 cents 差。
"""
import json, sys
from pathlib import Path
import numpy as np
import torch

ENGINE = Path("/data/nfs/xiaoyu/audio_edit/pitch_dit/engine")
sys.path.insert(0, str(ENGINE / "scripts")); sys.path.insert(0, str(ENGINE))
sys.path.insert(0, "/data/code/PythonProjects/pitchfix/weight_init")
sys.path.insert(0, "/data/code/PythonProjects/pitchfix")

import tune_pipeline as tp
import hybrid_f0 as hy

BASE = Path("/data/nfs/xiaoyu/audio_test_11_out")
OUT = Path("/data/nfs/xiaoyu/audio_edit/pitch_dit/tune_out_11")
OUT.mkdir(parents=True, exist_ok=True)
torch.cuda.set_device(0)
dev = "cuda:0"

names = sorted(p.name[:-9] for p in BASE.glob("*__default"))
res = {}
for nm in names:
    wd = BASE / f"{nm}__default" / "work"
    if not (wd / "ts_map_refined.npy").exists():
        res[nm] = {"error": "no work"}
        continue
    fu = tp.rmvpe_100(wd / "target_input.wav", dev)
    fr = tp.rmvpe_100(wd / "reference_input.wav", dev)
    am = np.load(wd / "ts_map_refined.npy").astype(np.int64)
    # 25Hz 配对（4 帧取中位，与 f0_pack 口径一致）
    def pool25(x):
        n = (len(x) // 4) * 4
        return np.median(x[:n].reshape(-1, 4), axis=1)
    u25, r25 = pool25(fu), pool25(fr)
    T = min(len(am), len(u25), len(r25))
    am_t = am[:T]
    valid = (am_t >= 0) & (am_t < len(r25))
    j = np.clip(am_t, 0, len(r25) - 1)
    pu, pr = u25[:T], r25[j]
    m = valid & (pu > 0) & (pr > 0)
    best_k, best_l1 = 0, None
    for k in (-2, -1, 0, 1, 2):
        l1 = float(np.mean(np.abs(np.log2(pu[m]) - np.log2(pr[m]) + k)))
        if best_l1 is None or l1 < best_l1:
            best_k, best_l1 = k, l1
    raw_l1 = float(np.mean(np.abs(np.log2(pu[m]) - np.log2(pr[m])))) * 12
    med_u = float(np.median(fu[fu > 0])) if (fu > 0).any() else 0.0
    med_r = float(np.median(fr[fr > 0])) if (fr > 0).any() else 0.0
    res[nm] = {"frames": int(T), "paired": int(m.sum()),
               "user_med_hz": round(med_u, 1), "ref_med_hz": round(med_r, 1),
               "user_voiced": round(float((fu > 0).mean()), 3),
               "ref_voiced": round(float((fr > 0).mean()), 3),
               "best_octave_k": int(best_k),
               "paired_abs_st_raw": round(raw_l1, 2),
               "paired_abs_st_after_k": round(best_l1 * 12, 2),
               "after_k_pair_abs_median_st": round(float(np.median(np.abs(
                   np.log2(pu[m]) - np.log2(pr[m]) + best_k))) * 12, 2)}
    print(nm, json.dumps(res[nm]), flush=True)

(OUT / "survey.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
