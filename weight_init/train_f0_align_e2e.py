#!/usr/bin/env python3
"""Full-scale multi-GPU f0-fidelity training of SoftDTWResAligner.

Uses the batched vectorized soft-DTW (fast_soft_dtw.py) — ~30-50x faster per
step than the per-cell reference implementation — and DataParallel over all
visible GPUs. Checkpoints and logs go to the models data disk by default
(__PFROOT__/models -> /mnt/nvme0n1p1/audio_edit/models).

Loss per step:
  mean semitone error of posterior-expected reference f0 vs ground-truth ori f0
  + w_softdtw * soft-DTW/N
  + anchor   * cosine distance between transformed and raw features
"""
from __future__ import annotations

import os
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))
WEIGHT = ROOT / "weight_init"
MODELS = ROOT / "models"
sys.path.insert(0, str(WEIGHT))

from dataset import NpzReader, build_feature, load_ids  # noqa: E402
from soft_dtw_res_align import SoftDTWResAligner, count_params  # noqa: E402
from fast_soft_dtw import soft_dtw_batched, posterior_batched_nograd  # noqa: E402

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


class FidelityLoss(nn.Module):
    """Per-sample fidelity loss; DataParallel-compatible forward."""

    def __init__(self, aligner: SoftDTWResAligner, w_softdtw: float, anchor_w: float):
        super().__init__()
        self.aligner = aligner
        self.w_softdtw = float(w_softdtw)
        self.anchor_w = float(anchor_w)

    def forward(self, ppg_ot, vec_ot, ppg_ts, vec_ts, f0_ref, f0_ori, tau: float):
        x = self.aligner.transform(ppg_ot, vec_ot)
        y = self.aligner.transform(ppg_ts, vec_ts)
        C = self.aligner.cost(x, y)  # (b,N,M)
        sd = soft_dtw_batched(C, self.aligner.band_rad, tau)  # (b,)
        E = torch.autograd.grad(sd.sum(), C, create_graph=True)[0]
        w = E / E.sum(-1, keepdim=True).clamp(min=1e-8)
        e_f0 = (w * f0_ref[:, None, :]).sum(-1)  # (b,N)
        mask = (f0_ori > 0) & (e_f0 > 1e-2)
        err = 12.0 * torch.abs(torch.log2(
            (e_f0[mask] + EPS) / (f0_ori[mask] + EPS))).mean()
        anchor = ((1.0 - (x * torch.nn.functional.normalize(
            ppg_ot, dim=-1)).sum(-1)).mean() * 0.5
            + (1.0 - (y * torch.nn.functional.normalize(
                ppg_ts, dim=-1)).sum(-1)).mean() * 0.5)
        loss = err + self.w_softdtw * (sd / C.shape[1]).mean() \
            + self.anchor_w * anchor
        return loss, err.detach(), sd.detach().mean(), anchor.detach()


@torch.no_grad()
def evaluate(model, baseline, ids, C, n_val, device, rng, band_rad, tau=0.1):
    chunks = [get_chunk(ids[int(rng.integers(0, len(ids)))], C, rng)
              for _ in range(n_val)]
    ppg_ot, vec_ot, ppg_ts, vec_ts, f0_ref, f0_ori = batch_arrays(chunks, device)

    def stats(m_):
        m_.eval()
        x = m_.transform(ppg_ot, vec_ot)
        y = m_.transform(ppg_ts, vec_ts)
        Cc = m_.cost(x, y)
        _, E = posterior_batched_nograd(Cc, band_rad, tau)
        w = E / E.sum(-1, keepdim=True).clamp(min=1e-8)
        e_f0 = (w * f0_ref[:, None, :]).sum(-1)
        mask = (f0_ori > 0) & (e_f0 > 1e-2)
        if mask.sum() == 0:
            return {"mean_st": -1.0}
        err = (12.0 * torch.abs(torch.log2(
            (e_f0[mask] + EPS) / (f0_ori[mask] + EPS)))).cpu().numpy()
        return {"mean_st": float(err.mean()),
                "median_st": float(np.median(err)),
                "pct_gt_0.5st": float((err > 0.5).mean()),
                "pct_gt_1st": float((err > 1.0).mean()),
                "voiced": int(mask.sum())}

    r = {"model": stats(model), "identity_baseline": stats(baseline)}
    model.train()
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ids", default=str(WEIGHT / "pitchfix_data/ids.txt"))
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--batch-per-gpu", type=int, default=16)
    p.add_argument("--chunk", type=int, default=160)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--anchor", type=float, default=0.1)
    p.add_argument("--w-softdtw", type=float, default=0.01)
    p.add_argument("--tau0", type=float, default=1.0)
    p.add_argument("--tau1", type=float, default=0.1)
    p.add_argument("--val-n", type=int, default=16)
    p.add_argument("--seed", type=int, default=20261105)
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--out", default=str(MODELS / "f0_align_e2e"))
    p.add_argument("--timing-test", action="store_true",
                   help="run 5 steps then exit (for wall-time estimation)")
    args = p.parse_args()

    device = "cuda:0"  # relative to CUDA_VISIBLE_DEVICES
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    n_gpu = torch.cuda.device_count()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train_ids, _ = load_ids(args.ids, 0.0, args.seed)
    ids = list(train_ids)
    aligner = SoftDTWResAligner().to(device)
    baseline = SoftDTWResAligner().to(device).eval()
    for q in baseline.parameters():
        q.requires_grad_(False)
    loss_mod = FidelityLoss(aligner, args.w_softdtw, args.anchor).to(device)
    if n_gpu > 1:
        loss_mod = nn.DataParallel(loss_mod)
    eff_batch = args.batch_per_gpu * n_gpu
    print(json.dumps({"params": count_params(aligner), "ids": len(ids),
                      "gpus": n_gpu, "batch_per_gpu": args.batch_per_gpu,
                      "effective_batch": eff_batch, "out": str(out)}),
          flush=True)

    ev0 = evaluate(aligner, baseline, ids, args.chunk, args.val_n, device, rng,
                   aligner.band_rad)
    print("EVAL_INIT " + json.dumps(ev0), flush=True)

    opt = torch.optim.AdamW(aligner.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.5 * (1.0 + math.cos(math.pi * s / args.steps)))
    t0 = time.time()
    max_steps = 5 if args.timing_test else args.steps
    for step in range(1, max_steps + 1):
        tau = args.tau0 + (args.tau1 - args.tau0) * step / args.steps
        chunks = [get_chunk(ids[int(rng.integers(0, len(ids)))], args.chunk, rng)
                  for _ in range(eff_batch)]
        batch = batch_arrays(chunks, device)
        loss, err, sd, anchor = loss_mod(*batch, tau)
        opt.zero_grad(set_to_none=True)
        loss.mean().backward()
        gn = torch.nn.utils.clip_grad_norm_(aligner.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 5 == 0 or step == 1:
            print("STEP " + json.dumps({
                "step": step, "tau": round(tau, 3),
                "f0_err_st": round(float(err.mean()), 4),
                "anchor_cos": round(float(1.0 - anchor.mean()), 4),
                "grad_norm": round(float(gn), 3),
                "elapsed": round(time.time() - t0, 1)}), flush=True)
        if step % args.save_every == 0:
            torch.save({"model": aligner.state_dict(), "step": step},
                       out / "latest.pt")

    if args.timing_test:
        wall = (time.time() - t0) / max_steps
        print(json.dumps({"timing_sec_per_step": wall,
                          "eta_hours_8k": wall * 8000 / 3600}), flush=True)
        return

    ev1 = evaluate(aligner, baseline, ids, args.chunk, args.val_n, device, rng,
                   aligner.band_rad)
    print("EVAL_FINAL " + json.dumps(ev1), flush=True)
    torch.save({"model": aligner.state_dict(), "eval_init": ev0,
                "eval_final": ev1, "steps": args.steps,
                "config": vars(args)}, out / "final.pt")
    torch.save({"model": aligner.state_dict(), "step": args.steps},
               out / "latest.pt")
    print("DONE " + str(out / "final.pt"), flush=True)


if __name__ == "__main__":
    main()
