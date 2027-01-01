#!/usr/bin/env python3
"""End-to-end F0-fidelity training of the residual soft alignment.

The supervision is the ground-truth ori f0: the soft alignment posterior
(expected mapping) warps reference (timeshift) f0 onto the outtune timeline,
and the loss is the semitone error against ori f0 on voiced frames. Gradients
flow through the posterior back into the residual feature blocks — directly
optimizing the quantity that matters (f0 placement), unlike alignment-loss-only
training which collapses the features.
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
from soft_dtw_res_align import (SoftDTWResAligner,  # noqa: E402
                                count_params, soft_posterior)

CACHE = WEIGHT / "pitchfix_data/cache"
PPG_DIM, VEC_DIM = 1280, 256
EPS = 1e-3


def pool25(x: np.ndarray, n: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)[: n * 4]
    if len(x) < n * 4:
        x = np.pad(x, (0, n * 4 - len(x)), mode="edge")
    return x.reshape(n, 4).mean(axis=1)


def load_route_feat(sid, route):
    with NpzReader(CACHE / route / f"{sid}.npz") as z:
        d = z.asdict()
    T = int(d["rvq_codes"].shape[1])
    return build_feature(d, T), T


def load_route_f0(sid, route, T):
    with NpzReader(CACHE / route / f"{sid}.npz") as z:
        f0 = np.asarray(z.read("f0"), dtype=np.float32)
    return pool25(f0, T)


def get_chunk(sid, C, rng):
    fot, tot = load_route_feat(sid, "outtune")
    fts, tts = load_route_feat(sid, "timeshift")
    foo = load_route_f0(sid, "ori", tot)
    fots = load_route_f0(sid, "timeshift", tts)
    lo = max(0, min(tot, tts) - C)
    start = int(rng.integers(0, lo + 1)) if lo > 0 else 0
    def cut(a):
        a = a[start:start + C]
        return np.pad(a, ((0, C - len(a)), (0, 0)) if a.ndim == 2
                      else (0, C - len(a)), mode="edge") if len(a) < C else a
    return cut(fot), cut(fts), cut(foo), cut(fots)


def batch_arrays(chunks, device):
    ot = torch.from_numpy(np.stack([c[0] for c in chunks])).to(device)
    ts = torch.from_numpy(np.stack([c[1] for c in chunks])).to(device)
    f0_ori = torch.from_numpy(np.stack([c[2] for c in chunks])).to(device)
    f0_ref = torch.from_numpy(np.stack([c[3] for c in chunks])).to(device)
    return (ot[..., :PPG_DIM], ot[..., PPG_DIM:PPG_DIM + VEC_DIM],
            ts[..., :PPG_DIM], ts[..., PPG_DIM:PPG_DIM + VEC_DIM],
            f0_ref, f0_ori)


def f0_fidelity_train(model, ppg_ot, vec_ot, ppg_ts, vec_ts, f0_ref, f0_ori,
                      tau):
    """可微: 后验期望替换 f0 vs ori f0 的平均半音误差 + 平均 soft-DTW/N。"""
    x = model.transform(ppg_ot, vec_ot)
    y = model.transform(ppg_ts, vec_ts)
    C = model.cost(x, y)
    errs, sds = [], []
    for b in range(C.shape[0]):
        c = C[b]
        sd, E = soft_posterior(c, model.band_rad, tau)
        w = E / E.sum(1, keepdim=True).clamp(min=1e-8)
        e_f0 = (w * f0_ref[b][None, :]).sum(1)
        mask = (f0_ori[b] > 0) & (e_f0 > 1e-2)
        if mask.sum() == 0:
            continue
        err = (12.0 * torch.abs(torch.log2(
            (e_f0[mask] + EPS) / (f0_ori[b][mask] + EPS)))).mean()
        errs.append(err)
        sds.append(sd / c.shape[0])
    if not errs:
        return None, None
    return torch.stack(errs).mean(), torch.stack(sds).mean()


def soft_posterior_nograd(cost_b, band_rad, tau):
    from neural_dtw import soft_dtw
    with torch.enable_grad():
        c = cost_b.detach().requires_grad_(True)
        sd = soft_dtw(c, band_rad, tau)
        E = torch.autograd.grad(sd, c, create_graph=False)[0]
    return float(sd.detach()), E.detach()


@torch.no_grad()
def evaluate(model, baseline, ids, C, n_val, device, rng):
    chunks = [get_chunk(ids[int(rng.integers(0, len(ids)))], C, rng)
              for _ in range(n_val)]
    ppg_ot, vec_ot, ppg_ts, vec_ts, f0_ref, f0_ori = batch_arrays(chunks, device)

    def stats(model_):
        model_.eval()
        x = model_.transform(ppg_ot, vec_ot)
        y = model_.transform(ppg_ts, vec_ts)
        Cc = model_.cost(x, y)
        all_err, voiced = [], 0
        for b in range(Cc.shape[0]):
            _, E = soft_posterior_nograd(Cc[b], model_.band_rad, 0.1)
            w = E / E.sum(1, keepdim=True).clamp(min=1e-8)
            e_f0 = (w * f0_ref[b][None, :]).sum(1)
            mask = (f0_ori[b] > 0) & (e_f0 > 1e-2)
            if mask.sum() == 0:
                continue
            err = (12.0 * torch.abs(torch.log2(
                (e_f0[mask] + EPS) / (f0_ori[b][mask] + EPS)))).cpu().numpy()
            all_err.append(err)
            voiced += int(mask.sum())
        e = np.concatenate(all_err)
        return {"mean_st": float(e.mean()), "median_st": float(np.median(e)),
                "pct_gt_0.5st": float((e > 0.5).mean()),
                "pct_gt_1st": float((e > 1.0).mean()),
                "voiced": voiced}

    r = {"model": stats(model), "identity_baseline": stats(baseline)}
    model.train()
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ids", default=str(WEIGHT / "pitchfix_data/ids.txt"))
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--chunk", type=int, default=160)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--anchor", type=float, default=0.1)
    p.add_argument("--w-softdtw", type=float, default=0.01)
    p.add_argument("--tau0", type=float, default=1.0)
    p.add_argument("--tau1", type=float, default=0.1)
    p.add_argument("--gpu", type=int, default=2)
    p.add_argument("--val-n", type=int, default=16)
    p.add_argument("--seed", type=int, default=20261105)
    p.add_argument("--out", default=str(WEIGHT / "runs/f0_align_e2e_smoke"))
    args = p.parse_args()
    torch.cuda.set_device(args.gpu)
    device = f"cuda:{args.gpu}"
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    train_ids, _ = load_ids(args.ids, 0.0, args.seed)
    ids = list(train_ids)
    model = SoftDTWResAligner().to(device)
    baseline = SoftDTWResAligner().to(device).eval()
    for q in baseline.parameters():
        q.requires_grad_(False)
    print(json.dumps({"params": count_params(model), "ids": len(ids)}),
          flush=True)

    ev0 = evaluate(model, baseline, ids, args.chunk, args.val_n, device, rng)
    print("EVAL_INIT " + json.dumps(ev0), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    log_path = Path(args.out)
    log_path.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for step in range(1, args.steps + 1):
        tau = args.tau0 + (args.tau1 - args.tau0) * step / args.steps
        chunks = [get_chunk(ids[int(rng.integers(0, len(ids)))], args.chunk, rng)
                  for _ in range(args.batch)]
        ppg_ot, vec_ot, ppg_ts, vec_ts, f0_ref, f0_ori = batch_arrays(chunks, device)
        err, sd = f0_fidelity_train(model, ppg_ot, vec_ot, ppg_ts, vec_ts,
                                    f0_ref, f0_ori, tau)
        if err is None:
            continue
        x = model.transform(ppg_ot, vec_ot)
        y = model.transform(ppg_ts, vec_ts)
        anchor = ((1.0 - (x * torch.nn.functional.normalize(
            ppg_ot, dim=-1)).sum(-1)).mean() * 0.5
            + (1.0 - (y * torch.nn.functional.normalize(
                ppg_ts, dim=-1)).sum(-1)).mean() * 0.5)
        loss = err + args.w_softdtw * sd + args.anchor * anchor
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 5 == 0 or step == 1:
            print("STEP " + json.dumps({
                "step": step, "tau": round(tau, 3),
                "f0_err_st": round(float(err), 4),
                "anchor_cos": round(float(1.0 - anchor), 4),
                "grad_norm": round(float(gn), 3),
                "elapsed": round(time.time() - t0, 1)}), flush=True)
        if step % 25 == 0:
            torch.save({"model": model.state_dict(), "step": step},
                       log_path / "latest.pt")

    ev1 = evaluate(model, baseline, ids, args.chunk, args.val_n, device, rng)
    print("EVAL_FINAL " + json.dumps(ev1), flush=True)
    torch.save({"model": model.state_dict(), "eval_init": ev0,
                "eval_final": ev1, "steps": args.steps},
               log_path / "latest.pt")
    print("DONE " + str(log_path / "latest.pt"))


if __name__ == "__main__":
    main()
