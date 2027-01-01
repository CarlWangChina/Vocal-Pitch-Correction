#!/usr/bin/env python3
"""Train CostGate on per-frame cost sequences (BCE, masked padding)."""
from __future__ import annotations

import os
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))
WEIGHT = ROOT / "weight_init"
MODELS = ROOT / "models"
import sys
sys.path.insert(0, str(WEIGHT))
from gate_model import CostGate, norm_cost, count_params  # noqa: E402


def load_ds(path):
    z = np.load(path, allow_pickle=False)
    cost, label, offset, kind = z["cost"], z["label"], z["offset"], z["kind"]
    samples = []
    for i in range(len(offset)):
        s, e = int(offset[i]), int(offset[i]) + (int(offset[i + 1]) - int(offset[i]) if i + 1 < len(offset) else len(cost) - int(offset[i]))
        samples.append({"cost": cost[s:e], "label": label[s:e], "kind": kind[i]})
    return samples


def boundary_mask(lab: np.ndarray, rad: int = 12) -> np.ndarray:
    """标签跳变前后 rad 帧不参与 loss/评测（卷积窗跨边界，标签不确定）。"""
    d = np.abs(np.diff(lab.astype(np.int8), prepend=int(lab[0])))
    idx = np.where(d > 0)[0]
    m = np.ones(len(lab), dtype=bool)
    for i in idx:
        m[max(0, i - rad):min(len(lab), i + rad)] = False
    return m


def make_batch(samples, idx, max_t):
    xs, ys, ms = [], [], []
    for i in idx:
        c = norm_cost(samples[i]["cost"])
        t = len(c)
        pad = max_t - t
        xs.append(np.pad(c, (0, pad), mode="constant"))
        ys.append(np.pad(samples[i]["label"].astype(np.float32), (0, pad)))
        m = np.pad((np.ones(t) * boundary_mask(samples[i]["label"])).astype(
            np.float32), (0, pad))
        ms.append(m)
    return (torch.from_numpy(np.stack(xs)[:, None, :]),
            torch.from_numpy(np.stack(ys)[:, None, :]),
            torch.from_numpy(np.stack(ms)[:, None, :]))


def smooth1d(x: torch.Tensor, k: int = 25) -> torch.Tensor:
    x = x.reshape(1, 1, -1)
    x = torch.nn.functional.pad(x, (k // 2, k // 2), mode="reflect")
    c = torch.nn.functional.conv1d(
        x, torch.ones(1, 1, k, device=x.device) / k).reshape(-1)
    return c


def metrics(gate, ys, ms, thr=0.5):
    g = gate.masked_select(ms > 0)
    y = ys.masked_select(ms > 0)
    pred = (g > thr).float()
    acc = (pred == y).float().mean().item()
    sing_recall = ((pred == 1) & (y == 1)).float().sum() / y.eq(1).float().sum().clamp(min=1)
    speech_recall = ((pred == 0) & (y == 0)).float().sum() / y.eq(0).float().sum().clamp(min=1)
    # ROC AUC (rank statistic)
    order = torch.argsort(g)
    ranks = torch.empty_like(g)
    ranks[order] = torch.arange(1, len(g) + 1, device=g.device, dtype=g.dtype)
    n1 = y.eq(1).sum().clamp(min=1)
    n0 = y.eq(0).sum().clamp(min=1)
    auc = ((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)).item()
    # 区域级（25 帧平滑，与推理时卷积窗一致）
    gs, ys_s, sel = [], [], []
    b = gate.shape[0]
    for i in range(b):
        m = ms[i, 0] > 0
        if m.sum() < 30:
            continue
        g_s = smooth1d(gate[i, 0])[m]
        y_s = smooth1d(ys[i, 0])[m]
        s = (y_s < 0.1) | (y_s > 0.9)
        gs.append(g_s[s])
        ys_s.append((y_s[s] > 0.5).float())
    if gs:
        g2 = torch.cat(gs)
        y2 = torch.cat(ys_s)
        order = torch.argsort(g2)
        ranks2 = torch.empty_like(g2)
        ranks2[order] = torch.arange(1, len(g2) + 1, device=g2.device,
                                     dtype=g2.dtype)
        n1 = y2.eq(1).sum().clamp(min=1)
        n0 = y2.eq(0).sum().clamp(min=1)
        auc_r = ((ranks2[y2 == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)).item()
    else:
        auc_r = 0.0
    return {"acc": round(acc, 4), "sing_recall": round(sing_recall.item(), 4),
            "speech_recall": round(speech_recall.item(), 4), "auc": round(auc, 4),
            "region_auc": round(auc_r, 4)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ds", default=str(WEIGHT / "pitchfix_data/gate_ds/gate_ds.npz"))
    p.add_argument("--gpu", type=int, default=2)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--kernel", type=int, default=25)
    p.add_argument("--seed", type=int, default=20261106)
    p.add_argument("--out", default=str(MODELS / "cost_gate"))
    args = p.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = f"cuda:{args.gpu}"
    torch.cuda.set_device(args.gpu)

    samples = load_ds(args.ds)
    n_val = max(1, len(samples) // 6)
    perm = rng.permutation(len(samples))
    val_idx, train_idx = perm[:n_val].tolist(), perm[n_val:].tolist()
    print(json.dumps({"samples": len(samples), "train": len(train_idx),
                      "val": len(val_idx), "params": count_params(CostGate(args.kernel))}),
          flush=True)

    model = CostGate(args.kernel).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    lossf = nn.BCELoss(reduction="none")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    best = 0.0
    for ep in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(train_idx)
        tot, nb = 0.0, 0
        for s in range(0, len(order), args.batch):
            idx = order[s:s + args.batch].tolist()
            max_t = max(len(samples[i]["cost"]) for i in idx)
            max_t = (max_t + 31) // 32 * 32
            x, y, m = make_batch(samples, idx, max_t)
            x, y, m = x.to(device), y.to(device), m.to(device)
            g = model(x)
            loss = (lossf(g, y) * m).sum() / m.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss)
            nb += 1
        if ep % 5 == 0 or ep == 1:
            model.eval()
            with torch.no_grad():
                idx = val_idx
                max_t = (max(len(samples[i]["cost"]) for i in idx) + 31) // 32 * 32
                x, y, m = make_batch(samples, idx, max_t)
                g = model(x.to(device))
                met = metrics(g, y.to(device), m.to(device))
            print(f"EP {ep} loss={tot / nb:.4f} val={json.dumps(met)}", flush=True)
            if met["acc"] > best:
                best = met["acc"]
                torch.save({"model": model.state_dict(),
                            "val": met, "kernel": args.kernel,
                            "ds": args.ds}, out / "best.pt")
    print("DONE best_acc=" + str(best), flush=True)


if __name__ == "__main__":
    main()
