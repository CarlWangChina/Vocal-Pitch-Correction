"""Exact-at-initialization DTW aligner with an optional differentiable loss."""

from __future__ import annotations

from typing import Optional, Sequence

import librosa
import numpy as np
import torch
from torch import nn


class NeuralDTWAligner(nn.Module):
    """Identity-initialized feature projection followed by the original hard DTW.

    The hard path deliberately uses librosa so that initialization preserves the
    existing solver's band, boundary, and tie-breaking behavior. Soft-DTW is an
    additional training loss; it does not replace the hard alignment output.
    """

    def __init__(
        self,
        feature_dim: int,
        max_shift_sec: float = 3.0,
        frame_hop_sec: float = 0.02,
        normalize_eps: float = 1e-8,
    ) -> None:
        super().__init__()
        if feature_dim <= 0:
            raise ValueError("feature_dim must be positive")

        self.feature_dim = int(feature_dim)
        self.proj = nn.Linear(self.feature_dim, self.feature_dim, bias=True)
        self.register_buffer("max_shift_sec", torch.tensor(float(max_shift_sec)))
        self.register_buffer("frame_hop_sec", torch.tensor(float(frame_hop_sec)))
        self.register_buffer("normalize_eps", torch.tensor(float(normalize_eps)))
        self.reset_projection()

    def reset_projection(self) -> None:
        with torch.no_grad():
            self.proj.weight.copy_(torch.eye(self.feature_dim))
            self.proj.bias.zero_()

    def get_config(self) -> dict:
        return {
            "feature_dim": self.feature_dim,
            "max_shift_sec": float(self.max_shift_sec),
            "frame_hop_sec": float(self.frame_hop_sec),
            "normalize_eps": float(self.normalize_eps),
        }

    def project_and_normalize(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2 or features.shape[-1] != self.feature_dim:
            raise ValueError(
                f"expected [frames, {self.feature_dim}], got {tuple(features.shape)}"
            )
        projected = self.proj(features)
        norm = torch.linalg.vector_norm(projected, ord=2, dim=-1, keepdim=True)
        return projected / (norm + self.normalize_eps)

    def cost_matrix(
        self, ori_features: torch.Tensor, ref_features: torch.Tensor
    ) -> torch.Tensor:
        ori = self.project_and_normalize(ori_features)
        ref = self.project_and_normalize(ref_features)
        return 1.0 - ori @ ref.transpose(0, 1)

    def band_rad(self, n: int, m: int) -> int:
        configured = int(float(self.max_shift_sec) / float(self.frame_hop_sec))
        return max(configured, abs(n - m))

    def hard_dtw(
        self,
        cost: torch.Tensor,
        segments: Optional[Sequence[Sequence[float]]] = None,
    ) -> tuple[list[int], float, Optional[list[float]]]:
        c_np = cost.detach().to(device="cpu", dtype=torch.float32).numpy()
        n, m = c_np.shape
        if n == 0 or m == 0:
            raise ValueError("DTW inputs must contain at least one frame")

        accumulated, path = librosa.sequence.dtw(
            C=c_np,
            global_constraints=True,
            band_rad=self.band_rad(n, m),
        )
        path = path[::-1]

        wav_time_map = np.full(n, -1, dtype=np.int32)
        for i, j in path:
            if wav_time_map[i] == -1:
                wav_time_map[i] = j

        last = 0
        for i in range(n):
            if wav_time_map[i] == -1:
                wav_time_map[i] = last
            else:
                last = wav_time_map[i]

        avg_cost = float(accumulated[-1, -1] / len(path))
        segment_costs = self._segment_costs(c_np, path, segments)
        return wav_time_map.tolist(), avg_cost, segment_costs

    def _segment_costs(
        self,
        cost: np.ndarray,
        path: np.ndarray,
        segments: Optional[Sequence[Sequence[float]]],
    ) -> Optional[list[float]]:
        if segments is None:
            return None

        n = cost.shape[0]
        hop = float(self.frame_hop_sec)
        seg_frames = []
        for begin, end in segments:
            if begin > end:
                begin, end = end, begin
            bf = max(0, int(begin / hop))
            ef = min(n - 1, int(end / hop))
            seg_frames.append((bf, ef) if bf <= ef else None)

        sums = [0.0] * len(seg_frames)
        counts = [0] * len(seg_frames)
        for i, j in path:
            for k, seg in enumerate(seg_frames):
                if seg is not None and seg[0] <= i <= seg[1]:
                    sums[k] += float(cost[i, j])
                    counts[k] += 1

        return [
            float(sums[k] / counts[k]) if counts[k] > 0 else -1.0
            for k in range(len(seg_frames))
        ]

    def forward(
        self,
        ori_features: torch.Tensor,
        ref_features: torch.Tensor,
        segments: Optional[Sequence[Sequence[float]]] = None,
        compute_soft: bool = False,
        tau: float = 0.1,
        return_cost: bool = False,
    ) -> dict:
        cost = self.cost_matrix(ori_features, ref_features)
        f0_map, avg_cost, segment_costs = self.hard_dtw(cost, segments)
        result = {
            "f0_map": f0_map,
            "avg_cost": avg_cost,
            "segment_costs": segment_costs,
        }
        if compute_soft:
            if tau <= 0:
                raise ValueError("tau must be positive")
            result["soft_dtw"] = soft_dtw(
                cost,
                band_rad=self.band_rad(*cost.shape),
                tau=float(tau),
            )
        if return_cost:
            result["cost_matrix"] = cost
        return result

    @staticmethod
    def upsample_map(mapping: Sequence[int]) -> list[int]:
        result = []
        for value in mapping:
            result.extend((int(value) * 2, int(value) * 2 + 1))
        return result


def soft_dtw(cost: torch.Tensor, band_rad: int, tau: float) -> torch.Tensor:
    """Banded Soft-DTW with autograd support, intended as a training loss.

    This clear dynamic-programming implementation prioritizes equivalence and
    testing over throughput. A production version can vectorize anti-diagonals.
    """
    if cost.ndim != 2:
        raise ValueError("cost must have shape [N, M]")
    n, m = cost.shape
    if n == 0 or m == 0:
        raise ValueError("cost must be non-empty")
    if band_rad < abs(n - m):
        raise ValueError("band_rad must include the DTW endpoint")

    rows: list[list[Optional[torch.Tensor]]] = [
        [None for _ in range(m + 1)] for _ in range(n + 1)
    ]
    infinity = cost.new_tensor(1e9)
    rows[0][0] = cost.sum() * 0.0

    for i in range(n + 1):
        for j in range(m + 1):
            if i == 0 and j == 0:
                continue
            if (
                i == 0
                or j == 0
                or abs((i - 1) - (j - 1)) > band_rad
            ):
                rows[i][j] = infinity
                continue

            predecessors = torch.stack(
                (rows[i - 1][j - 1], rows[i - 1][j], rows[i][j - 1])
            )
            rows[i][j] = cost[i - 1, j - 1] - tau * torch.logsumexp(
                -predecessors / tau, dim=0
            )

    return rows[n][m]
