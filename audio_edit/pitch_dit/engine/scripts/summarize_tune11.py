#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""汇总 11 首 tune_out_11 结果: user 输入 / pitch_dit 输出 / samoye 基线 三者 vs target f0。"""
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/data/nfs/xiaoyu/audio_edit/pitch_dit/engine/scripts")
sys.path.insert(0, "/data/nfs/xiaoyu/audio_edit/pitch_dit/engine")
import tune_pipeline as tp

OUT = Path("/data/nfs/xiaoyu/audio_edit/pitch_dit/tune_out_11")
rows = {}
for d in sorted(OUT.iterdir()):
    if not d.is_dir() or not (d / "metrics.json").exists():
        continue
    m = json.loads((d / "metrics.json").read_text())
    fu = np.load(d / "f0_user_rmvpe.npy")
    ft = np.load(d / "f0_target.npy")
    n = min(len(fu), len(ft))
    row = {"k": m["octave_adapt"]["k"],
           "user_vs_target": tp.f0_stats(fu[:n], ft),
           "out_vs_target": m["out_vs_target"],
           "out_vs_user": m["out_vs_user"],
           "baseline_vs_target": m.get("samoye_baseline_vs_target"),
           "dur_s": m["dur_out_s"], "total_s": m["total_s"]}
    rows[d.name] = row
    def fmt(x):
        if not x: return "-"
        return f"{x.get('cents_abs_median')}c/oct{x.get('octave_err_frac')}"
    print(f"{d.name:32s} k={row['k']} user={fmt(row['user_vs_target'])} "
          f"dit={fmt(row['out_vs_target'])} samoye={fmt(row['baseline_vs_target'])} {row['total_s']}s")

print("\n=== summary (median across songs) ===")
for key in ("user_vs_target", "out_vs_target", "baseline_vs_target"):
    c = [r[key]["cents_abs_median"] for r in rows.values() if r.get(key) and r[key].get("cents_abs_median") is not None]
    o = [r[key]["octave_err_frac"] for r in rows.values() if r.get(key) and r[key].get("octave_err_frac") is not None]
    if c:
        print(f"{key:20s} median cents={np.median(c):.1f} mean={np.mean(c):.1f} | oct_err median={np.median(o):.4f}")
print(f"songs={len(rows)}")
(OUT / "summary.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
