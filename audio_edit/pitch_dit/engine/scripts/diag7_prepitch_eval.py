#!/usr/bin/env python3
"""对比 orig(flat@常数) vs prepitch(WORLD@target 曲线) 的输出旋律质量: 轮廓相关 + 跳变率."""
import json, sys
from pathlib import Path
import numpy as np, soundfile as sf
ENGINE = Path("/data/nfs/xiaoyu/audio_edit/pitch_dit/engine")
sys.path.insert(0, str(ENGINE/"scripts")); sys.path.insert(0, str(ENGINE))
sys.path.insert(0, "/data/nfs/xiaoyu/audio_edit/audio_align_ace")
sys.path.insert(0, "/data/code/PythonProjects/pitchfix/weight_init")
import torch; torch.cuda.set_device(0); dev="cuda:0"
import tune_pipeline as tp
BASE = Path("/data/nfs/xiaoyu/audio_edit/pitch_dit")
rows = {}
for d in sorted((BASE/"tune_out_11").iterdir()):
    if not d.is_dir() or not (d/"metrics.json").exists(): continue
    name = d.name
    ft = np.load(d/"f0_target.npy").astype(np.float64)
    r = {}
    for tag, path in (("orig", d/"result.wav"), ("pre", BASE/"tune_out_11_prepitch"/name/"result.wav")):
        if not path.exists(): continue
        fo = tp.rmvpe_100(path, dev).astype(np.float64)
        n = min(len(fo), len(ft)); o, t = fo[:n], ft[:n]
        m = (o>0)&(t>0)
        lo, lt = np.log2(o[m]), np.log2(t[m])
        cc = float(np.corrcoef(lo-lo.mean(), lt-lt.mean())[0,1]) if m.sum()>100 else None
        # octave-folded
        d_st = np.abs(lo-lt)*12
        cents = float(np.median(np.abs(lo-lt))*1200)
        st = np.abs(np.diff(np.log2(o[o>0])))
        r[tag] = {"cents": round(cents,1), "contour_corr": round(cc,3) if cc else None,
                  "jump3": round(float((st>3).mean()),5), "jump5": round(float((st>5).mean()),5),
                  "voiced": round(float((o>0).mean()),3)}
    rows[name] = r
(BASE/"tune_out_11"/"diag7_prepitch_eval.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
for k,v in rows.items():
    print(k[:26], "orig", v.get("orig"), "\n", " "*26, "pre ", v.get("pre"))
