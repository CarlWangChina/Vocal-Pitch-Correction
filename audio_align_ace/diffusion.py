#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""条件 latent diffusion: 在 VAE 的 64 维 @25Hz 连续 latent 空间做扩散。

目标: 把 transformer 输出的 off-manifold latent(z_hat, 音准对但音质差)拉回 VAE 流形,
输出干净的 in-tune latent。条件 = concat([z_hat, z_ot]) 沿通道维, z_ot = outtune 的 on-manifold
latent(音色/流形参考, 但跑调)。

空间: x ∈ [-1,1]^64(先除以全局 fsq_scale 归一化), 序列长 T(默认 750=30s)。
模型: 1D conv UNet, 输入 concat([noisy 64, cond 128]) = 192 通道, 输出预测噪声 64 通道。
采样: DDPM(训练) + DDIM(推理加速)。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def get_beta_schedule(n_timesteps: int, beta_start: float = 1e-4, beta_end: float = 0.02,
                      schedule: str = "linear"):
    if schedule == "linear":
        return torch.linspace(beta_start, beta_end, n_timesteps)
    if schedule == "cosine":
        s = 0.008
        steps = n_timesteps + 1
        x = torch.linspace(0, n_timesteps, steps)
        alphas_cumprod = torch.cos(((x / n_timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - alphas_cumprod[1:] / alphas_cumprod[:-1]
        return torch.clip(betas, 0, 0.999)
    raise ValueError(f"未知 schedule: {schedule}")


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        emb = math.log(10000) / (half - 1)
        emb = torch.exp(torch.arange(half, device=t.device, dtype=torch.float32) * -emb)
        emb = t[:, None].float() * emb[None, :]
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


class ResBlock1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_emb_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, in_ch)
        self.conv1 = nn.Conv1d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(32, out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, 3, padding=1)
        self.time_mlp = nn.Sequential(nn.SiLU(), nn.Linear(time_emb_dim, out_ch))
        self.res = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_mlp(t_emb)[:, :, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return self.res(x) + self.dropout(h)


class Down1d(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv1d(ch, ch, 4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Up1d(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv1d(ch, ch, 3, padding=1)  # stride=1, 插值后细化

    def forward(self, x: torch.Tensor, tgt_len: int) -> torch.Tensor:
        x = F.interpolate(x, size=tgt_len, mode="nearest")
        return self.conv(x)


class UNet1d(nn.Module):
    """1D conv UNet, 输入 [B, C_in, T], 输出 [B, C_out, T]。"""

    def __init__(self, in_ch: int = 192, out_ch: int = 64, base: int = 128,
                 dim_mults=(1, 2, 4, 8), time_emb_dim: int = 256, dropout: float = 0.0):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim), nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )
        chs = [base * m for m in dim_mults]

        self.init_conv = nn.Conv1d(in_ch, base, 3, padding=1)

        self.downs = nn.ModuleList()
        prev = base
        for ch in chs:
            self.downs.append(nn.ModuleList([
                ResBlock1d(prev, ch, time_emb_dim, dropout),
                ResBlock1d(ch, ch, time_emb_dim, dropout),
                Down1d(ch),
            ]))
            prev = ch

        mid = chs[-1]
        self.mid1 = ResBlock1d(mid, mid, time_emb_dim, dropout)
        self.mid2 = ResBlock1d(mid, mid, time_emb_dim, dropout)

        self.ups = nn.ModuleList()
        for ch in reversed(chs):
            self.ups.append(nn.ModuleList([
                ResBlock1d(prev + ch, ch, time_emb_dim, dropout),
                ResBlock1d(ch, ch, time_emb_dim, dropout),
                Up1d(prev),   # 上采样的是进入本块的 h(prev 通道), 不是输出 ch
            ]))
            prev = ch

        self.out_norm = nn.GroupNorm(32, base)
        self.out_conv = nn.Conv1d(base, out_ch, 3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_mlp(t)
        h = self.init_conv(x)
        skips = []
        for b1, b2, down in self.downs:
            h = b1(h, t_emb)
            h = b2(h, t_emb)
            skips.append(h)
            h = down(h)
        h = self.mid1(h, t_emb)
        h = self.mid2(h, t_emb)
        for (b1, b2, up), skip in zip(self.ups, reversed(skips)):
            h = up(h, tgt_len=skip.shape[-1])   # 先上采样到 skip 长度
            h = torch.cat([h, skip], dim=1)     # 再拼接
            h = b1(h, t_emb)
            h = b2(h, t_emb)
        h = F.silu(self.out_norm(h))
        return self.out_conv(h)


class GaussianDiffusion(nn.Module):
    """epsilon-prediction DDPM/DDIM, 条件 cond 沿通道维 concat 到 noisy 输入。"""

    def __init__(self, denoiser: nn.Module, n_timesteps: int = 1000,
                 beta_start: float = 1e-4, beta_end: float = 0.02, schedule: str = "linear"):
        super().__init__()
        self.denoiser = denoiser
        self.n_timesteps = n_timesteps
        betas = get_beta_schedule(n_timesteps, beta_start, beta_end, schedule)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", alphas_cumprod.sqrt())
        self.register_buffer("sqrt_one_minus_alphas_cumprod", (1.0 - alphas_cumprod).sqrt())

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        a = self.sqrt_alphas_cumprod[t][:, None, None]
        b = self.sqrt_one_minus_alphas_cumprod[t][:, None, None]
        return a * x0 + b * noise

    def training_losses(self, x0: torch.Tensor, cond: torch.Tensor):
        """x0 [B,64,T] 干净目标(归一化), cond [B,128,T]。返回 eps 预测 MSE。"""
        B = x0.shape[0]
        t = torch.randint(0, self.n_timesteps, (B,), device=x0.device)
        noise = torch.randn_like(x0)
        x_t = self.q_sample(x0, t, noise)
        eps_pred = self.denoiser(torch.cat([x_t, cond], dim=1), t)
        return F.mse_loss(eps_pred, noise)

    @torch.no_grad()
    def sample_ddim(self, cond: torch.Tensor, n_steps: int = 50, eta: float = 0.0,
                    x_start: torch.Tensor | None = None, start_frac: float = 0.0):
        """DDIM 采样。cond [B,128,T]。返回 x0 [B,64,T]。
        若 x_start 给(SDEdit 精修), 从 start_frac 对应的噪声等级起步; 否则从纯高斯起步。"""
        B, _, T = cond.shape
        out_ch = 64
        device = cond.device

        if x_start is not None and start_frac > 0:
            t_start = int(self.n_timesteps * start_frac)
            t0 = torch.full((B,), t_start, device=device, dtype=torch.long)
            x = self.q_sample(x_start, t0, torch.randn_like(x_start))
            times = torch.linspace(t_start, 0, n_steps + 1).round().long().tolist()
        else:
            x = torch.randn(B, out_ch, T, device=device)
            times = torch.linspace(self.n_timesteps - 1, 0, n_steps + 1).round().long().tolist()

        times = sorted(set(times), reverse=True)   # 严格降序(高噪声 -> 0), 含 0

        for i in range(len(times) - 1):
            t = times[i]
            t_prev = times[i + 1]
            t_b = torch.full((B,), t, device=device, dtype=torch.long)
            eps = self.denoiser(torch.cat([x, cond], dim=1), t_b)
            a = self.alphas_cumprod[t]
            a_prev = self.alphas_cumprod[t_prev] if t_prev > 0 else torch.tensor(1.0, device=device)

            x0_pred = (x - (1 - a).sqrt() * eps) / a.sqrt().clamp(min=1e-4)
            x0_pred = x0_pred.clamp(-3.0, 3.0)     # 归一化空间 [-1,1], clamp 防爆炸
            sigma = eta * ((1 - a_prev) / (1 - a).clamp(min=1e-4)
                           * (1 - a / a_prev.clamp(min=1e-4))).clamp(min=0).sqrt()
            x = a_prev.sqrt() * x0_pred + (1 - a_prev - sigma ** 2).clamp(min=0).sqrt() * eps
            if eta > 0:
                x = x + sigma * torch.randn_like(x)
        return x
