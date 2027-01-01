#!/usr/bin/env python3
"""Quantify F0 misalignment of the frozen keypoint+DTW prior on training triples.

For each sid: replaced_f0[t] = timeshift_f0[ts_map[t]] (25 Hz), compared with
the ground-truth ori f0. Reports semitone error on voiced frames, voicing
agreement, and onset-adjacent error (misalignment hurts most at note onsets).
"""
from __future__ import annotations

import os
import argparse
import json
import sys
from pathlib import Path

import numpy as np

WEIGHT = Path(str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/weight_init")
sys.path.insert(0, str(WEIGHT))
from dataset import NpzReader, load_ids  # noqa: E402

CACHE = WEIGHT / "pitchfix_data/cache"
ALIGN = WEIGHT / "pitchfix_data/alignment"


def pool25(x: np.ndarray, n: int) -> np.ndarray:
    """100 Hz -> 25 Hz by 4-frame mean, trimmed to n frames."""
    x = x[: n * 4]
    if len(x) < n * 4:
        x = np.pad(x, (0, n * 4 - len(x)), mode="edge")
    return x.reshape(n, 4).mean(axis=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ids", default=str(WEIGHT / "pitchfix_data/ids.txt"))
    p.add_argument("--max-n", type=int, default=0, help="0=全部")
    args = p.parse_args()
    train_ids, _ = load_ids(args.ids, 0.0, 20261105)
    sids = list(train_ids)
    if args.max_n > 0:
        sids = sids[: args.max_n]

    abs_err = []       # |semitone error| per voiced frame
    big05, big1 = 0, 0
    voiced_total = 0
    voicing_tp, voicing_fn, voicing_fp = 0, 0, 0
    onset_err = []     # error at frames where ori f0 "jumps" (note onset)
    per_sid = []

    for sid in sids:
        ap = ALIGN / f"{sid}.npz"
        if not ap.is_file():
            continue
        with np.load(ap, allow_pickle=False) as z:
            ts_map = z["ts_map"].astype(np.int64)
        with NpzReader(CACHE / "timeshift" / f"{sid}.npz") as zts, \
                NpzReader(CACHE / "ori" / f"{sid}.npz") as zori:
            T_ts = int(zts.shape("rvq_codes")[1])
            f0_ts = np.asarray(zts.read("f0"), dtype=np.float32)
            T_ori = int(zori.shape("rvq_codes")[1])
            f0_ori = np.asarray(zori.read("f0"), dtype=np.float32)
        n = min(len(ts_map), T_ori)
        ts25 = pool25(f0_ts, T_ts)
        ori25 = pool25(f0_ori, n)
        rep = ts25[np.clip(ts_map[:n], 0, T_ts - 1)]

        v = (ori25 > 0) & (rep > 0)
        vt, vo = rep > 0, ori25 > 0
        voicing_tp += int((vt & vo).sum())
        voicing_fn += int((~vt & vo).sum())
        voicing_fp += int((vt & ~vo).sum())
        if v.sum() == 0:
            continue
        err = np.abs(12.0 * np.log2((ori25[v] + 1e-3) / (rep[v] + 1e-3)))
        abs_err.append(err)
        voiced_total += int(v.sum())
        big05 += int((err > 0.5).sum())
        big1 += int((err > 1.0).sum())
        # note onset: ori f0 change > 1 semitone between adjacent voiced frames
        d = np.abs(12.0 * np.log2((ori25[1:] + 1e-3) / (ori25[:-1] + 1e-3)))
        onset_mask = np.zeros(n, dtype=bool)
        onset_mask[1:] = d > 1.0
        ov = v & onset_mask
        if ov.sum() > 0:
            onset_err.append(np.abs(12.0 * np.log2(
                (ori25[ov] + 1e-3) / (rep[ov] + 1e-3))))
        per_sid.append(float(np.median(err)))

    all_err = np.concatenate(abs_err)
    onset_all = np.concatenate(onset_err) if onset_err else np.array([0.0])
    report = {
        "sids": len(per_sid),
        "voiced_frames": voiced_total,
        "mean_abs_semitone": float(all_err.mean()),
        "median_abs_semitone": float(np.median(all_err)),
        "p90_abs_semitone": float(np.percentile(all_err, 90)),
        "pct_gt_0.5st": big05 / voiced_total,
        "pct_gt_1st": big1 / voiced_total,
        "onset_mean_abs_semitone": float(onset_all.mean()),
        "onset_median_abs_semitone": float(np.median(onset_all)),
        "voicing_precision": voicing_tp / max(1, voicing_tp + voicing_fp),
        "voicing_recall": voicing_tp / max(1, voicing_tp + voicing_fn),
        "sid_median_of_median_st": float(np.median(per_sid)),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    out = WEIGHT / "runs/f0_misalign_baseline.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    print("saved:", out)


if __name__ == "__main__":
    main()
