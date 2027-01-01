#!/usr/bin/env python3
"""Refine a pair's alignment map locally with the trained f0-alignment model.

Two-stage: keep the verified keypoint+DTW prior map as the coarse anchor, then
let the learned residual features shift each frame within +-band frames:
  - restricted cost band around the prior path (learned feature transform)
  - monotone hard DP on the lattice -> integer map for RVQ codes
  - soft forward-backward posterior (tau) -> expected index curve (diagnostic)
Outputs ts_map_refined.npy + refine_stats.json into the work dir.

Lattice convention: state (t, k) at target row t corresponds to reference index
j = clip(prior[t] - band + k, 0, M-1), k in [0, 2B]. delta[t] = prior[t] -
prior[t-1]. Moves: diag (t-1,k-1+delta), up (t-1,k+delta), left (t,k-1).
"""
from __future__ import annotations

import os
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

WEIGHT = Path(str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/weight_init")
sys.path.insert(0, str(WEIGHT))
from soft_dtw_res_align import SoftDTWResAligner  # noqa: E402

PPG_DIM, VEC_DIM = 1280, 256
F0_COL = PPG_DIM + VEC_DIM  # build_feature 通道序 [ppg, vec, f0, pd, mel]


def restricted_cost_band(x, y, prior, band, device):
    """Cb[t, k] = 1 - cos(x[t], y[j]), j = clip(prior[t]-band+k, 0, M-1)."""
    M = y.shape[0]
    cols = []
    idx = torch.from_numpy(
        np.clip(prior[:, None] - band + np.arange(2 * band + 1)[None, :],
                0, M - 1)).to(device)
    yg = y[idx]                      # (T, 2B+1, D)
    Cb = 1.0 - (x[:, None, :] * yg).sum(-1)
    return Cb.cpu().numpy().astype(np.float64)


def hard_map_dp(Cb, delta):
    """Monotone argmin DP on the restricted lattice. Returns (T,) offsets k."""
    T, K = Cb.shape
    INF = 1e18
    dp = np.full((T, K), INF)
    par = np.zeros((T, K), dtype=np.int8)  # 1=diag 2=up 3=left
    dp[0] = Cb[0]
    k = np.arange(K)
    for t in range(1, T):
        dt = int(delta[t])
        prev = dp[t - 1]
        up = np.full(K, INF)
        diag = np.full(K, INF)
        iu = k + dt
        vm = (iu >= 0) & (iu < K)
        up[vm] = prev[iu[vm]]
        idg = k - 1 + dt
        vm = (idg >= 0) & (idg < K)
        diag[vm] = prev[idg[vm]]
        best = np.minimum(up, diag)
        bp = np.where(diag <= up, 1, 2)
        row = Cb[t].copy()
        for kk in range(K):
            if kk > 0 and dp[t, kk - 1] < best[kk]:
                best[kk] = dp[t, kk - 1]
                bp[kk] = 3
            dp[t, kk] = row[kk] + best[kk]
        par[t] = bp
    # backtrack: consume left chain at current row, then jump to prev row
    ks = np.zeros(T, dtype=np.int64)
    t = T - 1
    kk = int(np.argmin(dp[T - 1]))
    while True:
        while par[t, kk] == 3:
            kk -= 1
        ks[t] = kk
        if t == 0:
            break
        dt = int(delta[t])
        kk = kk - 1 + dt if par[t, kk] == 1 else kk + dt
        kk = int(np.clip(kk, 0, K - 1))
        t -= 1
    return ks


def soft_posterior_band(Cb_t, delta, tau):
    """Restricted-lattice soft forward-backward posterior. Cb_t (T,K) torch."""
    T, K = Cb_t.shape
    dev = Cb_t.device
    INF = Cb_t.new_tensor(1e9)
    R = torch.full((T, K), 1e9, device=dev)
    R[0] = Cb_t[0]
    k = torch.arange(K, device=dev)
    for t in range(1, T):
        dt = int(delta[t])
        up = torch.full((K,), 1e9, device=dev)
        diag = torch.full((K,), 1e9, device=dev)
        iu = k + dt
        vm = (iu >= 0) & (iu < K)
        up[vm] = R[t - 1, iu[vm]]
        idg = k - 1 + dt
        vm = (idg >= 0) & (idg < K)
        diag[vm] = R[t - 1, idg[vm]]
        best = -tau * torch.logsumexp(-torch.stack([up, diag]) / tau, dim=0)
        row = torch.empty(K, device=dev)
        for kk in range(K):
            if kk > 0:
                m = -tau * torch.logsumexp(
                    -torch.stack([best[kk], row[kk - 1]]) / tau, dim=0)
            else:
                m = best[kk]
            row[kk] = Cb_t[t, kk] + m
        R[t] = row
    S = -tau * torch.logsumexp(-R[T - 1] / tau, dim=0)
    # backward cost-to-go (exclusive of own C), right-to-left within a row
    G = torch.zeros((T, K), device=dev)
    for t in range(T - 2, -1, -1):
        dt1 = int(delta[t + 1])
        row_g = torch.empty(K, device=dev)
        for kk in range(K - 1, -1, -1):
            cand = []
            jn = kk + 1 - dt1  # diag successor (row t+1)
            if 0 <= jn < K:
                cand.append(Cb_t[t + 1, jn] + G[t + 1, jn])
            jn = kk - dt1      # up successor (row t+1)
            if 0 <= jn < K:
                cand.append(Cb_t[t + 1, jn] + G[t + 1, jn])
            if kk + 1 < K:     # left successor (same row)
                cand.append(Cb_t[t, kk + 1] + row_g[kk + 1])
            if not cand:
                # prior 位移超过 band 宽度(delta >= K)时, kk=K-1 这一格
                # 既无 row 后继也无左邻, 收敛集为空。用与 forward 一致的
                # 1e9 哨兵标记不可达, 否则 torch.stack 抛
                # "stack expects a non-empty TensorList" 直接崩掉整个 refine。
                row_g[kk] = INF
            else:
                row_g[kk] = -tau * torch.logsumexp(-torch.stack(cand) / tau, dim=0)
        G[t] = row_g
    E = torch.exp((R - S + G) / tau)
    E = torch.nan_to_num(E, nan=0.0, posinf=0.0, neginf=0.0)
    return E


def refine(work, ckpt, gpu, band, tau):
    device = f"cuda:{gpu}"
    torch.cuda.set_device(gpu)
    prior = np.load(work / "ts_map.npy").astype(np.int64)
    feat_ot = np.load(work / "target_feature.npy").astype(np.float32)
    feat_ref = np.load(work / "reference_feature.npy").astype(np.float32)

    model = SoftDTWResAligner().to(device)
    payload = torch.load(ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(payload["model"])
    model.eval()

    def transform(feat):
        ppg = torch.from_numpy(feat[..., :PPG_DIM]).to(device)
        vec = torch.from_numpy(feat[..., PPG_DIM:PPG_DIM + VEC_DIM]).to(device)
        with torch.no_grad():
            return model.transform(ppg, vec)

    x = transform(feat_ot)
    y = transform(feat_ref)
    T = min(len(x), len(prior))
    prior = prior[:T]
    x = x[:T]
    Cb = restricted_cost_band(x, y, prior, band, device)
    delta = np.diff(prior, prepend=prior[0])
    ks = hard_map_dp(Cb, delta)
    refined = np.clip(prior - band + ks, 0, len(feat_ref) - 1)

    E = soft_posterior_band(torch.from_numpy(Cb).to(device), delta, tau)
    w = E / E.sum(1, keepdim=True).clamp(min=1e-12)
    j_idx = torch.from_numpy(
        np.clip(prior[:, None] - band + np.arange(2 * band + 1)[None, :],
                0, len(feat_ref) - 1)).to(device)
    e_idx = (w * j_idx.float()).sum(1).cpu().numpy()
    e_idx = np.maximum.accumulate(e_idx)

    np.save(work / "ts_map_refined.npy", refined.astype(np.int32))
    np.save(work / "e_idx_refined.npy", e_idx.astype(np.float32))
    f0_ref = np.expm1(feat_ref[:, F0_COL].astype(np.float64))
    f0_prior = f0_ref[np.clip(prior, 0, len(f0_ref) - 1)]
    f0_new = f0_ref[refined]
    v = (f0_prior > 0) & (f0_new > 0)
    df = np.zeros(T)
    if v.sum():
        df[v] = np.abs(12.0 * np.log2((f0_new[v] + 1e-3) / (f0_prior[v] + 1e-3)))
    stats = {
        "frames": int(T), "band": band, "tau": tau,
        "mean_abs_shift_frames": float(np.abs(refined - prior).mean()),
        "p95_abs_shift_frames": float(np.percentile(np.abs(refined - prior), 95)),
        "frames_shifted_gt3": float((np.abs(refined - prior) > 3).mean()),
        "mean_f0_change_st": float(df[v].mean()) if v.sum() else 0.0,
        "median_f0_change_st": float(np.median(df[v])) if v.sum() else 0.0,
        "max_f0_change_st": float(df[v].max()) if v.sum() else 0.0,
        "ckpt": str(ckpt),
    }
    (work / "refine_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"ok": True, "work": str(work), **stats}, ensure_ascii=False))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work-dir", required=True)
    p.add_argument("--ckpt", default=str(WEIGHT / "runs/f0_align_e2e_smoke/latest.pt"))
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--band", type=int, default=25)
    p.add_argument("--tau", type=float, default=0.1)
    args = p.parse_args()
    refine(Path(args.work_dir), args.ckpt, args.gpu, args.band, args.tau)


if __name__ == "__main__":
    main()
