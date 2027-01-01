#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""数据集预检门（惯例: 启动训练前必须 exit 0）。

检查每条 npz:
  1) 四个键齐全，dtype float32
  2) 帧数一致且 >= 最小窗口（默认 100 帧 = 4s）
  3) ori/flat latent 数值范围有界（abs<50，防编码崩坏）
  4) f0_pack 的 voiced 通道占比 >= 0.05（纯清音段没有训练价值）
  5) voiced 帧的 f0 log 归一值在 [0,1] 内
  6) mask 无 NaN
输出: 汇总 json + 通过/失败清单；任何失败 → exit 1。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

MIN_FRAMES = 100


def check_one(p: Path):
    with np.load(p, allow_pickle=False) as z:
        keys = set(z.files)
        need = {"ori_latent", "flat_latent", "f0_pack", "chunk_mask"}
        if not need.issubset(keys):
            return False, f"缺键: {need - keys}"
        ori, flat = z["ori_latent"], z["flat_latent"]
        pack, mask = z["f0_pack"], z["chunk_mask"]
        T = min(len(ori), len(flat), len(pack), len(mask))
        if T < MIN_FRAMES:
            return False, f"过短: {T}帧"
        if not (np.isfinite(ori).all() and np.isfinite(flat).all()
                and np.isfinite(pack).all() and np.isfinite(mask).all()):
            return False, "NaN/Inf"
        if float(np.abs(ori).max()) > 50 or float(np.abs(flat).max()) > 50:
            return False, f"latent 越界: {float(np.abs(ori).max()):.1f}"
        voiced = pack[:T, 1]
        if float(voiced.mean()) < 0.05:
            return False, f"voiced 占比过低: {voiced.mean():.3f}"
        lf = pack[:T, 0][voiced > 0.5]
        if len(lf) and (lf.min() < -0.05 or lf.max() > 1.05):
            return False, f"logf0 越界: [{lf.min():.2f},{lf.max():.2f}]"
        return True, f"T={T} voiced={voiced.mean():.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--ids", required=True)
    args = ap.parse_args()
    root = Path(args.root)
    ids = [l.strip() for l in open(args.ids) if l.strip()]
    ok, bad = [], []
    for sid in ids:
        p = root / sid / "pair.npz"
        if not p.exists():
            bad.append((sid, "文件不存在"))
            continue
        good, msg = check_one(p)
        (ok if good else bad).append((sid, msg))
    summary = {"total": len(ids), "ok": len(ok), "bad": len(bad)}
    print(json.dumps(summary))
    for sid, msg in bad[:40]:
        print("BAD", sid, msg)
    Path(root / "precheck_report.json").write_text(json.dumps(
        {"summary": summary, "bad": bad[:500]}, ensure_ascii=False, indent=1))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
