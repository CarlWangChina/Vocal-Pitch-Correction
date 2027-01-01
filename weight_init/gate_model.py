#!/usr/bin/env python3
"""Cost-gate model: conv over +-0.5 s cost window -> per-frame open probability.

Frame rate 25 Hz -> 0.5 s = 12 frames -> kernel size 25 (trainable).
The threshold behavior is learned by the conv; no explicit scalar threshold.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class CostGate(nn.Module):
    def __init__(self, kernel: int = 25, channels: int = 16, in_ch: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, channels, kernel, padding=kernel // 2),
            nn.GELU(),
            nn.Conv1d(channels, channels, 1),
            nn.GELU(),
            nn.Conv1d(channels, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x (B,C,T) normalized features -> gate (B,1,T) in (0,1)."""
        return torch.sigmoid(self.net(x))


def norm_cost(c: np.ndarray) -> np.ndarray:
    """Per-clip normalization so the threshold transfers across pairs."""
    pos = c[c > 0]
    med = float(np.median(pos)) if len(pos) else 1.0
    return np.clip(c / (med + 1e-6), 0.0, 20.0).astype(np.float32)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
