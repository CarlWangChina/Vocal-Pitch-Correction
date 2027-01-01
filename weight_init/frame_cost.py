#!/usr/bin/env python3
"""Per-frame expected alignment cost from the trained SoftDTWResAligner.

Validated against the full-matrix soft-DTW posterior (corr = 1.0000):
  - split target rows into overlapping chunks; per chunk build the true
    banded submatrix C[i, j] for j in [s-band, e+band) with outside-band
    cells set to 1e4
  - batched soft-DTW over chunks; E = d(soft-DTW)/dC is the visit posterior
  - c_i = sum_j E_ij C_ij / sum_j E_ij  (expected cost of target frame i)
  - chunk overlap: first `band` rows of each chunk discarded (path-start
    boundary effect), taken from the previous chunk instead

c_t high  -> no good match in the reference (speech, noise, unrelated audio)
c_t low   -> aligned singing
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))
WEIGHT = ROOT / "weight_init"
sys.path.insert(0, str(WEIGHT))

from soft_dtw_res_align import SoftDTWResAligner  # noqa: E402
from fast_soft_dtw import soft_dtw_batched  # noqa: E402

PPG_DIM, VEC_DIM = 1280, 256
FEAT = PPG_DIM + VEC_DIM


def load_aligner(ckpt_path, gpu=2):
    model = SoftDTWResAligner().to(f"cuda:{gpu}")
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(payload["model"])
    model.eval()
    return model


@torch.no_grad()
def transform_feat(model, feat, gpu=2):
    ppg = torch.from_numpy(feat[..., :PPG_DIM]).float().to(f"cuda:{gpu}")
    vec = torch.from_numpy(feat[..., PPG_DIM:FEAT]).float().to(f"cuda:{gpu}")
    return model.transform(ppg, vec)


def frame_cost(model, feat_tgt, feat_ref, gpu=2, tau=0.1, band=75,
               chunk=2000, path=None, want_min=False):
    """(T,D),(N,D) -> per-target-frame expected cost (T,) numpy float32.

    path: optional (T,) int, coarse ref index per target frame (e.g. from
    keypoint alignment / ts_map). The soft-DTW band is centered on path[i]
    instead of the diagonal, so pairs with large global rhythm deviation
    (target much longer than reference) stay inside the band. Unmapped
    frames (path[i] < 0) fall back to the diagonal.

    With want_min=True returns (c_expected, c_min); c_min is the per-frame
    in-band minimum cost ("does ANY nearby reference frame match"), which
    separates non-matching audio better than the posterior-expected cost
    on full-length real pairs. NaN = no in-band reference coverage.
    """
    dev = f"cuda:{gpu}"
    x = transform_feat(model, feat_tgt, gpu)          # (T,D)
    y = transform_feat(model, feat_ref, gpu)          # (N,D)
    T, N = x.shape[0], y.shape[0]
    band = int(band)
    overlap = band
    if path is None:
        path = np.arange(T)
    else:
        path = np.asarray(path).astype(np.int64).copy()
        path[path < 0] = np.arange(T)[path < 0]
    out = np.full(T, np.nan, dtype=np.float32)
    out_min = np.full(T, np.nan, dtype=np.float32) if want_min else None
    done = np.zeros(T, dtype=bool)
    s = 0
    while s < T:
        e = min(T, s + chunk)
        p = torch.from_numpy(path[s:e]).to(dev)       # (t,) local band centers
        # 窗在 path 范围两侧各留 overlap 余量, 吸收 soft-DTW 起点边界效应
        j0 = int(max(0, path[s:e].min() - band - overlap))
        j1 = int(min(N, path[s:e].max() + band + overlap + 1))
        lo = 0 if s == 0 else overlap
        hi = e
        if j1 <= j0:
            # 目标段已完全超出参考范围: 无覆盖, 记 NaN
            out[s + lo:s + (hi - s)] = np.nan
            done[s + lo:hi] = True
            s = e - overlap if e < T else T
            continue
        C = model.cost(x[s:e][None], y[j0:j1][None])[0]   # (t, n)
        j = torch.arange(j0, j1, device=dev)[None, :]
        C = C.masked_fill((j - p[:, None]).abs() > band, 1e4)
        t, n = C.shape
        with torch.enable_grad():
            c = C.detach().requires_grad_(True)
            sd = soft_dtw_batched(c[None], max(t, n) + 1, tau)
            E = torch.autograd.grad(sd.sum(), c)[0]
        E = E.detach()
        c_row = (E * C).sum(-1) / E.sum(-1).clamp(min=1e-8)
        c_row = c_row.cpu().numpy()
        has = (C < 5000).any(-1).cpu().numpy()
        # 带内没有任何有效参考单元(如 path 落在参考尾部之外) -> 无覆盖
        c_row[~has] = np.nan
        # 带内最小代价: "附近是否存在任何可匹配参考帧"
        cmin_row = torch.where(C < 5000, C, torch.full_like(C, float("inf")))
        cmin_row = cmin_row.amin(-1).cpu().numpy()
        cmin_row[~has] = np.nan
        keep_from = 0 if s == 0 else overlap
        lo, hi = s + keep_from, e
        out[lo:hi] = c_row[keep_from:]
        if out_min is not None:
            out_min[lo:hi] = cmin_row[keep_from:]
        done[lo:hi] = True
        s = e - overlap if e < T else T
    assert done.all(), f"frame_cost coverage gap: {int((~done).sum())} frames"
    if out_min is not None:
        return out, out_min
    return out
