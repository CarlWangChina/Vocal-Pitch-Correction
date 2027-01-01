#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RVQ 码本训练 + 编解码工具(量化在 ACE-Step VAE latent 上, 64 维 @25Hz)。

为什么 RVQ 而非 FSQ: FSQ 是固定网格, 不约束 latent 流形; RVQ 码本从真实 latent 学出,
任何码都映回 near-on-manifold latent, 从根上消除 decoder 对 off-manifold latent 的
250Hz 载波外推(见 memory audio-align-250hz-drone)。默认 16 层 x 2048, 逐层残差。

训练: 逐层残差 Lloyd's k-means(纯 torch, 无 sklearn/faiss 依赖)。每层对上一层残差做
向量量化, 一个 pass = 全量 assign + 精确均值重算, 死码字(整 pass 零分配)重置到随机数据点。

依赖: 只 import ../audio_align_ace/vae_fsq.py 的 VAE 工具, 全在 acestep env 跑。
"""
from __future__ import annotations

import os
import math
import sys
from pathlib import Path

import numpy as np
import torch

ACE_DIR = str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/audio_align_ace"
sys.path.insert(0, str(ACE_DIR))

from vae_fsq import decode_audio_stereo, encode_chunked, load_vae  # noqa: E402


# --------------------------------------------------------------------------- #
# 核心: 码本训练 / 编解码
# --------------------------------------------------------------------------- #
def init_codebook(data: torch.Tensor, V: int, seed: int) -> torch.Tensor:
    """随机采样 V 个数据点做初始码字(无放回优先, 不够则重复)。"""
    N = data.shape[0]
    g = torch.Generator(device=data.device).manual_seed(seed)
    if V <= N:
        idx = torch.randperm(N, generator=g, device=data.device)[:V]
        return data[idx].clone()
    idx = torch.cat([
        torch.arange(N, device=data.device),
        torch.randint(0, N, (V - N,), generator=g, device=data.device),
    ])
    return data[idx].clone()


def _nearest(x: torch.Tensor, cb: torch.Tensor) -> torch.Tensor:
    """x (b, D), cb (V, D) -> idx (b,) 最近码字索引(欧氏距离平方)。

    用 matmul 展开 ||x-c||^2 = x^2 + c^2 - 2 x·c^T, 避免显式 (b, V, D) 大张量,
    走 cuBLAS, 大样本下快一个量级。
    """
    x2 = (x * x).sum(-1, keepdim=True)                  # (b, 1)
    c2 = (cb * cb).sum(-1, keepdim=True)                # (V, 1)
    d = x2 + c2.t() - 2.0 * (x @ cb.t())                # (b, V)
    return d.argmin(dim=1)


@torch.no_grad()
def _assign_all(data: torch.Tensor, cb: torch.Tensor, chunk: int = 8192) -> torch.Tensor:
    """data (N,D) -> idx (N,) 最近码字, 分块算距离防 OOM。"""
    N = data.shape[0]
    idx = torch.empty(N, dtype=torch.long, device=data.device)
    for s in range(0, N, chunk):
        idx[s:s + chunk] = _nearest(data[s:s + chunk], cb)
    return idx


@torch.no_grad()
def train_rvq(data: torch.Tensor, Q: int, V: int, iters: int = 20,
              seed: int = 0, batch_size: int = 4096, device: str = "cuda:0"):
    """逐层残差 Lloyd's k-means 训练码本。

    data: (N, D) float32(整批 latent 帧, 可能上百万帧)。Q=层数, V=每层码字数。
    返回 (codebook (Q, V, D) float32, snrs [每层累计重构 SNR dB])。
    """
    D = data.shape[1]
    data = data.to(device)
    codebook = torch.zeros(Q, V, D, dtype=data.dtype, device=device)
    residual = data
    sig = data.pow(2).sum()          # 原始信号能量(SNR 分母参考)
    snrs = []
    for q in range(Q):
        cb = init_codebook(residual, V, seed + q)
        N = residual.shape[0]
        rng = torch.Generator(device=device).manual_seed(seed + q + 1000)
        for it in range(iters):
            perm = torch.randperm(N, generator=rng, device=device)
            sum_x = torch.zeros_like(cb)
            cnt = torch.zeros(V, device=device)
            for s in range(0, N, batch_size):
                bidx = perm[s:s + batch_size]
                x = residual[bidx]
                idx = _nearest(x, cb)
                sum_x.index_add_(0, idx, x)
                cnt.index_add_(0, idx, torch.ones(idx.shape[0], device=device))
            live = cnt > 0
            cb[live] = sum_x[live] / cnt[live].unsqueeze(-1)   # 精确均值
            # 死码字重置到随机数据点(保证覆盖流形)
            dead = cnt == 0
            if dead.any():
                n_dead = int(dead.sum())
                cb[dead] = residual[torch.randint(0, N, (n_dead,), generator=rng, device=device)]
        codebook[q] = cb
        # 本层残差 -> 下一层训练目标
        idx = _assign_all(residual, cb)
        residual = residual - cb[idx]
        snr = 10.0 * math.log10(float(sig / max(residual.pow(2).sum(), 1e-12)))
        snrs.append(snr)
    return codebook, snrs


@torch.no_grad()
def rvq_encode(lat: torch.Tensor, codebook: torch.Tensor) -> np.ndarray:
    """lat (T, D) -> codes (Q, T) int16。逐层贪心: 残差 = lat - 已量化重构。"""
    codebook = codebook.to(lat.device)
    Q = codebook.shape[0]
    T = lat.shape[0]
    codes = torch.zeros(Q, T, dtype=torch.long, device=lat.device)
    residual = lat
    for q in range(Q):
        idx = _assign_all(residual, codebook[q])
        codes[q] = idx
        residual = residual - codebook[q][idx]
    return codes.cpu().numpy().astype(np.int16)


@torch.no_grad()
def rvq_decode(codes: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    """codes (Q, T) -> latent (T, D)。逐层码字求和。"""
    codebook = codebook.to(codes.device)
    Q, T = codes.shape
    lat = torch.zeros(T, codebook.shape[-1], device=codes.device, dtype=codebook.dtype)
    for q in range(Q):
        lat = lat + codebook[q][codes[q].long()]
    return lat


def recon_snr(lat: torch.Tensor, codebook: torch.Tensor) -> float:
    """lat (T, D) -> RVQ 往返重构 SNR(dB)。"""
    c = rvq_encode(lat, codebook)
    rec = rvq_decode(torch.from_numpy(c).to(lat.device), codebook)
    err = (rec - lat).pow(2).sum()
    sig = lat.pow(2).sum()
    return 10.0 * math.log10(float(sig / max(err, 1e-12)))


def load_codebook(path: str, device: str = "cuda:0") -> torch.Tensor:
    """加载 rvq_codebook.npy (Q, V, D) -> torch tensor。"""
    return torch.from_numpy(np.load(path)).float().to(device)


# --------------------------------------------------------------------------- #
# 数据采集: 采样若干首 ori -> VAE encode -> 拼接成 (N, D) latent
# --------------------------------------------------------------------------- #
def collect_latents(ids, cache_dir, sample, device, dtype, ffmpeg="ffmpeg", log=None):
    """对前 sample 首 ori 跑 VAE encode, 返回拼接后的 latent (N, 64) float32 on CPU。

    ids: 完整 id 列表; cache_dir: data/cache; 返回 (latent_cpu, done, failed)。
    """
    ids = list(ids[:sample]) if sample else list(ids)
    vae = load_vae(device=device, dtype="float32" if dtype == torch.float32 else "bfloat16")
    parts = []
    done = failed = 0
    for k, sid in enumerate(ids):
        npz_path = cache_dir / "ori" / f"{sid}.npz"
        if not npz_path.exists():
            failed += 1
            continue
        try:
            import json
            with np.load(npz_path, allow_pickle=False) as z:
                m = z["meta"]
                meta = m.item() if getattr(m, "ndim", 1) == 0 else str(m)
                src = json.loads(meta)["src"]
            wav = decode_audio_stereo(src, ffmpeg=ffmpeg)
            lat = encode_chunked(wav, vae, dtype)          # [T, 64] on GPU
            parts.append(lat.float().cpu())                # 转 CPU 释放 GPU
            done += 1
        except Exception:  # noqa: BLE001
            failed += 1
            if log:
                import traceback
                log.warning("采样 %s 失败:\n%s", sid, traceback.format_exc())
        if log and (k + 1) % 20 == 0:
            log.info("[采样 %d/%d] 完成 %d 失败 %d", k + 1, len(ids), done, failed)
    del vae
    torch.cuda.empty_cache()
    if not parts:
        raise RuntimeError("没有采到任何 latent, 检查 cache/audio_ori 是否就绪")
    lat = torch.cat(parts, dim=0)
    if log:
        log.info("共采到 %d 帧 latent (%.1fM), shape %s", lat.shape[0], lat.shape[0] / 1e6, tuple(lat.shape))
    return lat, done, failed
