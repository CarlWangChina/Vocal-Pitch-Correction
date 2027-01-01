"""Batched, anti-diagonal-vectorized banded Soft-DTW.

Numerically equivalent to neural_dtw.soft_dtw (per-sample), but:
  - processes the whole batch at once: cost (B, N, M)
  - each anti-diagonal is one vectorized op instead of per-cell python loop

Original: (N+1)*(M+1) python cells, each stack+logsumexp -> ~26k tensor ops
for a 160x160 chunk. This version: N+M diagonals, each one batched op.
"""
from __future__ import annotations

import torch


def soft_dtw_batched(cost: torch.Tensor, band_rad: int, tau: float) -> torch.Tensor:
    """Banded Soft-DTW. cost (B,N,M) -> soft-DTW value per sample (B,)."""
    if cost.ndim != 3:
        raise ValueError("cost must have shape [B, N, M]")
    B, N, M = cost.shape
    if N == 0 or M == 0:
        raise ValueError("cost must be non-empty")
    if band_rad < abs(N - M):
        raise ValueError("band_rad must include the DTW endpoint")

    R = cost.new_full((B, N + 2, M + 2), float("inf"))
    R[:, 0, 0] = 0.0
    dev = cost.device
    for d in range(1, N + M + 1):
        i_lo = max(1, d - M)
        i_hi = min(N, d - 1)
        i = torch.arange(i_lo, i_hi + 1, device=dev)
        j = d - i
        keep = (i - j).abs() <= band_rad
        ii, jj = i[keep], j[keep]
        pred = torch.stack(
            (R[:, ii - 1, jj - 1], R[:, ii - 1, jj], R[:, ii, jj - 1]),
            dim=-1,
        )  # (B, L, 3)
        val = cost[:, ii - 1, jj - 1] - tau * torch.logsumexp(-pred / tau, dim=-1)
        R[:, ii, jj] = val
    return R[:, N, M]


def soft_posterior_batched(cost: torch.Tensor, band_rad: int, tau: float):
    """Soft-DTW value (B,) and expected-visit matrix E (B,N,M), differentiable."""
    sd = soft_dtw_batched(cost, band_rad, tau)
    E = torch.autograd.grad(sd.sum(), cost, create_graph=True)[0]
    return sd, E


def posterior_batched_nograd(cost: torch.Tensor, band_rad: int, tau: float):
    """Expected-visit matrix E (B,N,M) without building a second-order graph."""
    with torch.enable_grad():
        c = cost.detach().requires_grad_(True)
        sd = soft_dtw_batched(c, band_rad, tau)
        E = torch.autograd.grad(sd.sum(), c)[0]
    return sd.detach(), E.detach()
