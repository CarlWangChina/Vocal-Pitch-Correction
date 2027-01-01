#!/usr/bin/env python3
"""Soft-DTW + zero-init residual blocks on ppg/vec before alignment.

Motivation: replace the frozen keypoint+Hard-DTW prior with a differentiable
alignment whose input features can adapt. Residual MLPs (zero-initialized) are
inserted on the HuBERT(ppg) and speaker(vec) branches before the cosine cost
matrix; Soft-DTW (tau-annealed, Sakoe-Chiba band) is the training objective,
plus a cosine anchor that keeps transformed features close to the originals to
prevent alignment-collapse (all frames -> one vector -> cost 0).
"""
from __future__ import annotations

import os
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
from pathlib import Path

WEIGHT = Path(str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/weight_init")
sys.path.insert(0, str(WEIGHT))
from neural_dtw import soft_dtw  # noqa: E402


class ResidualTransform(nn.Module):
    """x + MLP(x), MLP output zero-initialized -> exact identity at start."""

    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return x + self.net(x)


class SoftDTWResAligner(nn.Module):
    def __init__(self, ppg_dim=1280, vec_dim=256,
                 hidden_ppg=512, hidden_vec=128,
                 max_shift_sec=3.0, frame_hop_sec=0.04):
        super().__init__()
        self.ppg_res = ResidualTransform(ppg_dim, hidden_ppg)
        self.vec_res = ResidualTransform(vec_dim, hidden_vec)
        self.vec_proj = nn.Linear(vec_dim, ppg_dim, bias=False)
        nn.init.zeros_(self.vec_proj.weight)
        self.max_shift_sec = float(max_shift_sec)
        self.frame_hop_sec = float(frame_hop_sec)

    @property
    def band_rad(self) -> int:
        return int(round(self.max_shift_sec / self.frame_hop_sec))

    def transform(self, ppg, vec):
        """ppg (B,T,1280), vec (B,T,256) -> normalized combined feature."""
        x = self.ppg_res(ppg) + self.vec_proj(self.vec_res(vec))
        return F.normalize(x, dim=-1)

    @staticmethod
    def cost(x, y):
        """cosine distance cost matrix, x (B,N,D), y (B,M,D) -> (B,N,M)."""
        return 1.0 - torch.bmm(x, y.transpose(1, 2))

    def forward(self, ppg_ot, vec_ot, ppg_ts, vec_ts, tau):
        x = self.transform(ppg_ot, vec_ot)
        y = self.transform(ppg_ts, vec_ts)
        c = self.cost(x, y)
        losses = []
        for b in range(c.shape[0]):
            losses.append(soft_dtw(c[b], self.band_rad, tau) / c.shape[1])
        soft = torch.stack(losses).mean()
        with torch.no_grad():
            x0 = F.normalize(ppg_ot, dim=-1)
            y0 = F.normalize(ppg_ts, dim=-1)
        anchor = ((1.0 - (x * x0).sum(-1)).mean()
                  + (1.0 - (y * y0).sum(-1)).mean()) * 0.5
        return {"loss_soft_dtw": soft, "anchor": anchor,
                "x": x.detach(), "y": y.detach()}

    @torch.no_grad()
    def hard_map(self, ppg_ot, vec_ot, ppg_ts, vec_ts):
        """Greedy-free monotone hard alignment via accumulated cost (CPU)."""
        x = self.transform(ppg_ot, vec_ot).cpu()
        y = self.transform(ppg_ts, vec_ts).cpu()
        c = (1.0 - torch.bmm(x, y.transpose(1, 2))).numpy()
        n, m = c.shape[1], c.shape[2]
        band = self.band_rad
        import numpy as np
        maps = []
        for b in range(c.shape[0]):
            D = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
            D[0, 0] = 0.0
            P = np.zeros((n + 1, m + 1), dtype=np.int8)  # 1=diag 2=up 3=left
            for i in range(1, n + 1):
                j_lo = max(1, i - band)
                j_hi = min(m, i + band)
                for j in range(j_lo, j_hi + 1):
                    cand = (D[i - 1, j - 1], D[i - 1, j], D[i, j - 1])
                    k = int(np.argmin(cand))
                    D[i, j] = cand[k] + c[b, i - 1, j - 1]
                    P[i, j] = (1, 2, 3)[k]
            moves = []
            i, j = n, m
            while i > 0 and j > 0:
                t = int(P[i, j])
                moves.append(t)
                if t == 1:
                    i -= 1
                    j -= 1
                elif t == 2:
                    i -= 1
                else:
                    j -= 1
            # 正向重放: 对角步输出映射; 上步重复上一 j; 左步只推进参考轴。
            # 结果对每个目标帧恰好一条映射, 长度恒为 n。
            mapping = []
            j = 0
            for t in reversed(moves):
                if t == 1:
                    mapping.append(j)
                    j += 1
                elif t == 2:
                    mapping.append(j)
                else:
                    j += 1
            maps.append(np.array(mapping, dtype=np.int64))
        return maps


def soft_posterior(cost_b: torch.Tensor, band_rad: int, tau: float):
    """期望对齐矩阵 E = d(soft-DTW)/dC, 行=目标帧, 列=参考帧。

    Cuturi & Blondel: soft-DTW 对代价矩阵的梯度即路径后验下每个代价单元
    的期望访问次数(软对齐矩阵)。create_graph=True 使 E 可微, 梯度可继续
    回流到代价矩阵(进而回到特征变换残差块)。
    """
    sd = soft_dtw(cost_b, band_rad, tau)
    E = torch.autograd.grad(sd, cost_b, create_graph=True)[0]
    return sd, E


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
