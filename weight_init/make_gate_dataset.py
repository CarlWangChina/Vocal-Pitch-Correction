#!/usr/bin/env python3
"""Build the gate training dataset: per-frame cost + labels.

Three sample kinds per id (25 Hz frames):
  pos   : outtune window vs timeshift window           -> label 1
  neg   : TTS speech window vs timeshift window         -> label 0
  mixed : [outtune | TTS | outtune] vs timeshift span   -> labels 1/0/1

Labels come from construction, not from a threshold — the threshold is what
the gate model must learn (and what we later calibrate on TTS speech).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))
WEIGHT = ROOT / "weight_init"
sys.path.insert(0, str(WEIGHT))

from dataset import NpzReader, build_feature, load_ids  # noqa: E402
from frame_cost import load_aligner, frame_cost  # noqa: E402

CACHE = WEIGHT / "pitchfix_data/cache"
PPG_DIM, VEC_DIM = 1280, 256
FEAT = PPG_DIM + VEC_DIM


def load_route_feat(sid, route):
    with NpzReader(CACHE / route / f"{sid}.npz") as z:
        d = z.asdict()
    T = int(d["rvq_codes"].shape[1])
    return build_feature(d, T)[:, :FEAT]


def sample_windows(rng, T, l1_range=(50, 80), tts_range=(35, 60),
                   l2_range=(50, 80)):
    l1 = int(rng.integers(*l1_range))
    l_tts = int(rng.integers(*tts_range))
    l2 = int(rng.integers(*l2_range))
    need = l1 + l_tts + l2
    if T < need + 10:
        return None
    a = int(rng.integers(0, T - need))
    return a, l1, l_tts, l2


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ids", default=str(WEIGHT / "pitchfix_data/ids.txt"))
    p.add_argument("--full-cache", action="store_true",
                   help="用全量缓存 (outtune, ori) 配对（样本更长）")
    p.add_argument("--ref-route", default="timeshift",
                   help="参考 route；full-cache 时用 ori")
    p.add_argument("--tts-feat-dir", required=True)
    p.add_argument("--ckpt", default=str(
        ROOT / "models/f0_align_e2e/final.pt"))
    p.add_argument("--gpu", type=int, default=2)
    p.add_argument("--n-train", type=int, default=1500)
    p.add_argument("--n-val", type=int, default=300)
    p.add_argument("--windows-per-id", type=int, default=2)
    p.add_argument("--max-shift", type=int, default=50)
    p.add_argument("--seed", type=int, default=20261106)
    p.add_argument("--out", default=str(WEIGHT / "pitchfix_data/gate_ds"))
    args = p.parse_args()
    torch.cuda.set_device(args.gpu)
    rng = np.random.default_rng(args.seed)
    ref_route = "ori" if args.full_cache else args.ref_route
    train_ids, _ = load_ids(args.ids, 0.0, args.seed)
    base = list(train_ids)
    if args.full_cache:
        # 全量缓存: (outtune, ori) 同旋律配对, 长度充足
        pool = [f[:-4] for f in os.listdir(CACHE / "outtune")]
        rng.shuffle(pool)
        sel = []
        for sid in pool:
            if (CACHE / "ori" / f"{sid}.npz").exists():
                sel.append(sid)
            if len(sel) >= args.n_train + args.n_val:
                break
    else:
        sel = [base[int(rng.integers(0, len(base)))]
               for _ in range(args.n_train + args.n_val)]

    tts_dir = Path(args.tts_feat_dir)
    tts_feats = [np.load(f)[:, :FEAT] for f in sorted(tts_dir.glob("*.npy"))]
    print(f"ids={len(sel)} tts_feats={len(tts_feats)}", flush=True)
    model = load_aligner(args.ckpt, args.gpu)

    def shifted(feat, shift):
        """同内容按 shift 帧平移的伪参考（正值=参考滞后）。"""
        if shift == 0:
            return feat.copy()
        out = np.empty_like(feat)
        if shift > 0:
            out[:shift] = feat[0]
            out[shift:] = feat[:-shift]
        else:
            out[shift:] = feat[-1]
            out[:shift] = feat[-shift:]
        return out

    costs, labels, kinds = [], [], []
    for k, sid in enumerate(sel):
        try:
            fot = load_route_feat(sid, "outtune")
        except Exception as e:
            print(f"skip {sid}: {repr(e)[:120]}", flush=True)
            continue
        T = len(fot)
        for _ in range(args.windows_per_id):
            w = sample_windows(rng, T)
            if w is None:
                continue
            a, l1, l_tts, l2 = w
            tf = tts_feats[int(rng.integers(0, len(tts_feats)))]
            if len(tf) < l_tts:
                tf = np.pad(tf, ((0, l_tts - len(tf)), (0, 0)), mode="edge")
            t0 = int(rng.integers(0, len(tf) - l_tts))
            tts = tf[t0:t0 + l_tts]
            sh = int(rng.integers(-args.max_shift, args.max_shift + 1))

            # pos: 唱歌 vs 同内容平移参考（带内可对齐）
            pos_t = fot[a:a + l1]
            pos_r = shifted(fot, sh)[a:a + l1]
            costs.append(frame_cost(model, pos_t, pos_r, args.gpu))
            labels.append(np.ones(l1, dtype=np.int8))
            kinds.append("pos")
            # neg: TTS vs 唱歌参考
            neg_t = tts
            seg = int(rng.integers(0, max(1, T - l_tts)))
            neg_r = shifted(fot, sh)[seg:seg + l_tts]
            costs.append(frame_cost(model, neg_t, neg_r, args.gpu))
            labels.append(np.zeros(l_tts, dtype=np.int8))
            kinds.append("neg")
            # mixed: [唱歌 | TTS | 唱歌] vs 对应平移参考
            mix_t = np.concatenate(
                [fot[a:a + l1], tts, fot[a + l1:a + l1 + l2]], axis=0)
            mix_r = shifted(fot, sh)[a:a + l1 + l2]
            costs.append(frame_cost(model, mix_t, mix_r, args.gpu))
            labels.append(np.concatenate(
                [np.ones(l1, dtype=np.int8), np.zeros(l_tts, dtype=np.int8),
                 np.ones(l2, dtype=np.int8)]))
            kinds.append("mixed")
        if (k + 1) % 50 == 0:
            print(f"{k + 1}/{len(sel)} ids done, samples={len(costs)}",
                  flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    offset = np.concatenate([[0], np.cumsum([len(c) for c in costs])[:-1]])
    np.savez_compressed(
        out / "gate_ds.npz",
        cost=np.concatenate(costs).astype(np.float32),
        label=np.concatenate(labels),
        offset=offset.astype(np.int64),
        kind=np.array(kinds),
        ids=np.array(sel),
    )
    meta = {"samples": len(costs), "frames": int(offset[-1] + len(costs[-1])),
            "split": {"train": args.n_train, "val": args.n_val},
            "ckpt": args.ckpt}
    (out / "gate_ds_meta.json").write_text(json.dumps(meta, indent=2))
    print("DONE " + json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
