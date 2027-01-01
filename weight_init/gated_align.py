#!/usr/bin/env python3
"""GatedAlignment: 把 f0 对齐(SoftDTWResAligner)和门控(CostGate)封装成
一个 torch 模块, 整个流程可导, 可以端到端联合训练。

数据流(与推理一致, 全部在 torch 内):
  feat_tgt (T,1638), feat_ref (N,1638)  ->  [ppg|vec|f0|pd|mel]
    ppg/vec -> aligner.transform (残差块+vec_proj+归一化) -> 余弦代价 C
    C + 粗对齐 path -> 带状 soft-DTW 后验 E
      c_exp = sum_j E*C / sum_j E        (可导)
      c_min = softmin_j(C, in-band)      (可导, tau_softmin 可调)
    gate 输入通道: [标准化 f0, 标准化 pd, 归一化 c_min] -> Conv1d 门控概率

differentiable=False 时数值与 frame_cost.py 完全一致(推理模式)。
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
WEIGHT = Path(str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/weight_init")
sys.path.insert(0, str(WEIGHT))
from soft_dtw_res_align import SoftDTWResAligner  # noqa: E402
from fast_soft_dtw import soft_dtw_batched  # noqa: E402
from gate_model import CostGate  # noqa: E402

PPG_DIM, VEC_DIM = 1280, 256
FEAT = PPG_DIM + VEC_DIM
CH_F0, CH_PD, CH_CMIN = 0, 1, 2


class GatedAlignment(nn.Module):
    """对齐 + 门控一体模块。

    forward(feat_tgt, feat_ref, path=None) ->
      dict(gate_prob (T,), c_exp (T,), c_min (T,), cov (T,) bool,
           mask (T,) bool [gate>0.5])
    NaN 表示该帧无参考覆盖(带内无任何有效参考帧), 门控对其输出 1(不静音)。
    """

    def __init__(self, aligner_ckpt: str, gate_ckpt: str,
                 train_aligner: bool = False, train_gate: bool = True,
                 tau: float = 0.1, tau_softmin: float = 0.05,
                 band: int = 75, chunk: int = 2000):
        super().__init__()
        self.tau = float(tau)
        self.tau_softmin = float(tau_softmin)
        self.band = int(band)
        self.chunk = int(chunk)
        self.overlap = self.band

        self.aligner = SoftDTWResAligner()
        pa = torch.load(aligner_ckpt, map_location="cpu", weights_only=True)
        self.aligner.load_state_dict(pa["model"])
        if not train_aligner:
            for p_ in self.aligner.parameters():
                p_.requires_grad_(False)

        pg = torch.load(gate_ckpt, map_location="cpu", weights_only=True)
        self.gate = CostGate(pg["kernel"], in_ch=int(pg.get("in_ch", 1)))
        self.gate.load_state_dict(pg["model"])
        if not train_gate:
            for p_ in self.gate.parameters():
                p_.requires_grad_(False)
        self.register_buffer(
            "scaler", torch.tensor(
                [pg.get("scaler", {}).get("f0_mean", 5.58),
                 pg.get("scaler", {}).get("f0_std", 0.281),
                 pg.get("scaler", {}).get("pd_mean", 0.642),
                 pg.get("scaler", {}).get("pd_std", 0.354)],
                dtype=torch.float32))

    def transform(self, feat):
        ppg = feat[..., :PPG_DIM]
        vec = feat[..., PPG_DIM:FEAT]
        return self.aligner.transform(ppg, vec)

    @staticmethod
    def _cost(x, y):
        return 1.0 - torch.bmm(x, y.transpose(1, 2))

    def _chunk_stats(self, x, y, path_t, differentiable):
        """分块计算 c_exp / c_min, 与 frame_cost 相同的 overlap 丢弃策略."""
        T, N = x.shape[0], y.shape[0]
        dev = x.device
        band, overlap = self.band, self.overlap
        nan = float("nan")
        out_exp = torch.full((T,), nan, device=dev)
        out_min = torch.full((T,), nan, device=dev)
        s = 0
        while s < T:
            e = min(T, s + self.chunk)
            p = path_t[s:e]
            j0 = max(0, int(path_t[s:e].min().item()) - band - overlap)
            j1 = min(N, int(path_t[s:e].max().item()) + band + overlap + 1)
            if j1 <= j0:
                s = e - overlap if e < T else T
                continue
            C = self._cost(x[s:e][None], y[j0:j1][None])[0]
            j = torch.arange(j0, j1, device=dev)[None, :]
            Cm = C.masked_fill((j - p[:, None]).abs() > band, 1e4)
            t, n = Cm.shape
            grad_mode = torch.is_grad_enabled() and differentiable
            with torch.enable_grad():
                cc = Cm if grad_mode else Cm.detach().requires_grad_(True)
                sd = soft_dtw_batched(cc[None], max(t, n) + 1, self.tau)
                E = torch.autograd.grad(sd.sum(), cc,
                                        create_graph=grad_mode)[0]
            if not grad_mode:
                E = E.detach()
            c_exp = (E * Cm).sum(-1) / E.sum(-1).clamp(min=1e-8)
            c_min = -self.tau_softmin * torch.logsumexp(-Cm / self.tau_softmin,
                                                        dim=-1)
            has = (Cm < 5000).any(-1)
            c_exp = torch.where(has, c_exp, torch.full_like(c_exp, nan))
            c_min = torch.where(has, c_min, torch.full_like(c_min, nan))
            keep_from = 0 if s == 0 else overlap
            out_exp[s + keep_from:e] = c_exp[keep_from:]
            out_min[s + keep_from:e] = c_min[keep_from:]
            s = e - overlap if e < T else T
        return out_exp, out_min

    def forward(self, feat_tgt, feat_ref, path=None,
                differentiable: bool = False):
        dev = next(self.parameters()).device
        if not torch.is_tensor(feat_tgt):
            feat_tgt = torch.from_numpy(np.asarray(feat_tgt)).float()
        if not torch.is_tensor(feat_ref):
            feat_ref = torch.from_numpy(np.asarray(feat_ref)).float()
        feat_tgt = feat_tgt.to(dev)
        feat_ref = feat_ref.to(dev)
        T = feat_tgt.shape[0]
        if path is None:
            path = np.arange(T)
        path = np.asarray(path).astype(np.int64).copy()
        path[path < 0] = np.arange(T)[path < 0]
        path_t = torch.from_numpy(path).to(dev)

        x = self.transform(feat_tgt)
        y = self.transform(feat_ref)
        c_exp, c_min = self._chunk_stats(x, y, path_t, differentiable)

        # 门控输入通道
        f0 = (feat_tgt[:, FEAT] - self.scaler[0]) / self.scaler[1]
        pd = (feat_tgt[:, FEAT + 1] - self.scaler[2]) / self.scaler[3]
        pos = c_min[(c_min > 0) & torch.isfinite(c_min)]
        med = pos.median() if pos.numel() else torch.tensor(1.0, device=dev)
        cch = (c_min / (med + 1e-6)).clamp(0.0, 20.0)
        cov = torch.isfinite(c_min)
        x3 = torch.stack([
            torch.where(torch.isfinite(f0), f0, torch.zeros_like(f0)),
            torch.where(torch.isfinite(pd), pd, torch.zeros_like(pd)),
            torch.where(cov, cch, torch.zeros_like(cch))], dim=0)
        gprob = self.gate(x3[None])[0, 0]
        gprob = torch.where(cov, gprob, torch.ones_like(gprob))
        return {"gate_prob": gprob, "c_exp": c_exp, "c_min": c_min,
                "cov": cov, "mask": gprob > 0.5}

    # ---- 联合训练辅助 ----
    def gate_loss(self, out, label, boundary_rad: int = 12):
        """对门控输出算 BCE(标签跳变前后 boundary_rad 帧屏蔽)。

        out: forward 返回值; label: (T,) float 0/1。
        对齐部分的可导性由 forward(differentiable=True) 提供,
        梯度可经 c_min 通道回流到 aligner(若 train_aligner=True)。
        """
        lab = torch.as_tensor(label, device=out["gate_prob"].device).float()
        d = (lab - torch.roll(lab, 1, 0)).abs()
        d[0] = 0.0
        m = torch.ones_like(lab)
        idx = torch.where(d > 0)[0]
        for i in idx.tolist():
            m[max(0, i - boundary_rad):min(len(lab), i + boundary_rad)] = 0.0
        bce = F.binary_cross_entropy(out["gate_prob"], lab,
                                     reduction="none")
        return (bce * m).sum() / m.sum().clamp(min=1.0)


def load_gated(aligner_ckpt, gate_ckpt, gpu=2, **kw):
    dev = f"cuda:{gpu}" if torch.cuda.is_available() else "cpu"
    m = GatedAlignment(aligner_ckpt, gate_ckpt, **kw).to(dev)
    m.eval()
    return m
