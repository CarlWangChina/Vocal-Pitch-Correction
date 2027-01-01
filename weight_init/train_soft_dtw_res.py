#!/usr/bin/env python3
"""Smoke-train Soft-DTW + residual-block alignment on cached pitchfix triples.

Verifies, on 8s-class chunks: (1) residual blocks do not collapse the features
(anchor cosine stays high); (2) soft-DTW cost actually decreases; (3) the
learned hard map stays close to the identity-baseline hard map (sanity: better
alignment, not a degenerate one).
"""
from __future__ import annotations

import os
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))
WEIGHT = ROOT / "weight_init"
sys.path.insert(0, str(WEIGHT))

from dataset import NpzReader, build_feature, load_ids  # noqa: E402
from soft_dtw_res_align import SoftDTWResAligner, count_params  # noqa: E402

CACHE = WEIGHT / "pitchfix_data/cache"
PPG_DIM, VEC_DIM = 1280, 256


def load_route(sid, route):
    """-> (feat25 (T,1638), T) built on the 25 Hz grid."""
    with NpzReader(CACHE / route / f"{sid}.npz") as z:
        d = z.asdict()
    T = int(d["rvq_codes"].shape[1])
    return build_feature(d, T), T


def get_chunk(sid, C, rng):
    fot, tot = load_route(sid, "outtune")
    fts, tts = load_route(sid, "timeshift")
    lo = max(0, min(tot, tts) - C)
    start = int(rng.integers(0, lo + 1)) if lo > 0 else 0
    a = fot[start:start + C]
    b = fts[start:start + C]
    if len(a) < C:  # 短音频边缘填充, 两端保持同步, 不影响对角对齐
        a = np.pad(a, ((0, C - len(a)), (0, 0)), mode="edge")
        b = np.pad(b, ((0, C - len(b)), (0, 0)), mode="edge")
    return a, b


def split_feats(feat):
    return feat[..., :PPG_DIM], feat[..., PPG_DIM:PPG_DIM + VEC_DIM]


def batch_arrays(chunks, device):
    ot = torch.from_numpy(np.stack([c[0] for c in chunks])).to(device)
    ts = torch.from_numpy(np.stack([c[1] for c in chunks])).to(device)
    return split_feats(ot) + split_feats(ts)


@torch.no_grad()
def evaluate(model, ids, C, n_val, device, rng):
    model.eval()
    chunks = [get_chunk(ids[int(rng.integers(0, len(ids)))], C, rng)
              for _ in range(n_val)]
    ppg_ot, vec_ot, ppg_ts, vec_ts = batch_arrays(chunks, device)
    out = model(ppg_ot, vec_ot, ppg_ts, vec_ts, tau=0.1)
    learned = model.hard_map(ppg_ot, vec_ot, ppg_ts, vec_ts)
    model.train()
    # identity baseline hard map (normalized raw ppg cosine cost)
    base = SoftDTWResAligner().to(device)  # zero-init => transform == normalize
    base_maps = base.hard_map(ppg_ot, vec_ot, ppg_ts, vec_ts)
    agree, close = [], []
    for a, b in zip(learned, base_maps):
        d = np.abs(a.astype(np.int64) - b.astype(np.int64))
        agree.append(float((d == 0).mean()))
        close.append(float((d <= 1).mean()))
    return {
        "soft_dtw_tau0.1": float(out["loss_soft_dtw"]),
        "anchor_cos": float(1.0 - out["anchor"]),
        "hardmap_exact_vs_identity": float(np.mean(agree)),
        "hardmap_within1_vs_identity": float(np.mean(close)),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ids", default=str(WEIGHT / "pitchfix_data/ids.txt"))
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--chunk", type=int, default=160, help="每样本帧数(25Hz)")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--anchor", type=float, default=0.1)
    p.add_argument("--tau0", type=float, default=1.0)
    p.add_argument("--tau1", type=float, default=0.1)
    p.add_argument("--gpu", type=int, default=2)
    p.add_argument("--val-n", type=int, default=16)
    p.add_argument("--seed", type=int, default=20261105)
    p.add_argument("--out", default=str(WEIGHT / "runs/soft_dtw_res_smoke"))
    args = p.parse_args()
    torch.cuda.set_device(args.gpu)
    device = f"cuda:{args.gpu}"
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    train_ids, _val_ids = load_ids(args.ids, 0.0, args.seed)
    ids = list(train_ids)
    model = SoftDTWResAligner().to(device)
    print(json.dumps({"params": count_params(model), "band_rad": model.band_rad,
                      "train_ids": len(ids)}, ensure_ascii=False))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    ev0 = evaluate(model, ids, args.chunk, args.val_n, device, rng)
    print("EVAL_INIT " + json.dumps(ev0, ensure_ascii=False))

    t0 = time.time()
    log_path = Path(args.out)
    log_path.mkdir(parents=True, exist_ok=True)
    for step in range(1, args.steps + 1):
        frac = step / args.steps
        tau = args.tau0 + (args.tau1 - args.tau0) * frac
        chunks = [get_chunk(ids[int(rng.integers(0, len(ids)))], args.chunk, rng)
                  for _ in range(args.batch)]
        ppg_ot, vec_ot, ppg_ts, vec_ts = batch_arrays(chunks, device)
        out = model(ppg_ot, vec_ot, ppg_ts, vec_ts, tau)
        loss = out["loss_soft_dtw"] + args.anchor * out["anchor"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 10 == 0 or step == 1:
            msg = {"step": step, "tau": round(tau, 3),
                   "soft_dtw": round(float(out["loss_soft_dtw"]), 4),
                   "anchor_cos": round(float(1.0 - out["anchor"]), 4),
                   "grad_norm": round(float(gn), 3),
                   "elapsed": round(time.time() - t0, 1)}
            print("STEP " + json.dumps(msg), flush=True)
        if step % 25 == 0:
            torch.save({"model": model.state_dict(), "step": step},
                       log_path / "latest.pt")

    ev1 = evaluate(model, ids, args.chunk, args.val_n, device, rng)
    print("EVAL_FINAL " + json.dumps(ev1, ensure_ascii=False))
    torch.save({"model": model.state_dict(),
                "config": {"ppg_dim": PPG_DIM, "vec_dim": VEC_DIM,
                           "max_shift_sec": model.max_shift_sec},
                "eval_init": ev0, "eval_final": ev1,
                "steps": args.steps},
               log_path / "latest.pt")
    (log_path / "smoke_result.json").write_text(
        json.dumps({"eval_init": ev0, "eval_final": ev1,
                    "params": count_params(model)}, ensure_ascii=False,
                   indent=2) + "\n", encoding="utf-8")
    print("DONE " + str(log_path / "latest.pt"))


if __name__ == "__main__":
    main()
