#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ACE-Step VAE + FSQ 共享工具: VAE 加载/编解码, FSQ 编解码, 全局 scale 计算。

VAE = AutoencoderOobleck(48kHz 立体声, 连续 latent 64 维 @ 25Hz)。
FSQ = 每维独立 L 级均匀量化(无码本), 量化前每维除以全局 scale。

关键: 训练/推理必须共用同一个 fsq_scale.npy(全局, 跨训练集算), 不能用 per-clip amax,
否则每首的量化网格漂移, 模型学不出稳定映射(这是与 fsq_roundtrip.py 的唯一本质区别)。
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import numpy as np
import torch

VADIR = str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/models/ace-step/vae"
SR = 48000
DOWNSAMPLE = 1920        # 48kHz -> 25Hz 的下采样比(VAE latent 帧间隔样本数)


def load_vae(device: str = "cuda:0", dtype: str = "float32"):
    """加载 AutoencoderOobleck VAE, eval 模式。dtype: float32 / bfloat16。"""
    from diffusers.models import AutoencoderOobleck

    dt = torch.float32 if dtype == "float32" else torch.bfloat16
    vae = AutoencoderOobleck.from_pretrained(VADIR)
    return vae.to(device=device, dtype=dt).eval()


def decode_audio_stereo(src, sr: int = SR, ffmpeg: str = "ffmpeg"):
    """用 ffmpeg 解码成 48kHz 立体声 float32 [2, S](mono 则 repeat 2 通道)。

    数据集是 mp3/m4a, soundfile 读不了 AAC, 统一走 ffmpeg 管道。
    """
    cmd = [ffmpeg, "-v", "error", "-i", str(src), "-vn",
           "-ac", "2", "-ar", str(sr), "-f", "f32le", "-acodec", "pcm_f32le", "-"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg 解码失败({src}): {proc.stderr.decode(errors='replace')[-400:]}")
    x = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    if x.size == 0:
        raise RuntimeError(f"解码结果为空: {src}")
    wav = torch.from_numpy(x).reshape(-1, 2).T  # [2, S]
    return wav.clamp(-1.0, 1.0)


def _device(vae):
    return next(vae.parameters()).device


def encode(wav, vae, dtype: torch.dtype = torch.float32):
    """wav [2,S] -> latent [T,64](连续)。"""
    dev = _device(vae)
    with torch.inference_mode():
        z = vae.encode(wav.unsqueeze(0).to(device=dev, dtype=dtype)).latent_dist.mode()
    return z[0].transpose(0, 1)  # [T, 64]


def encode_chunked(wav, vae, dtype: torch.dtype = torch.float32,
                   chunk_sec: float = 30.0, halo_sec: float = 1.0):
    """wav [2,S] -> latent [T,64], 分块编码避免长音频 OOM。

    每块 chunk_sec 秒, 块间重叠 2*halo_sec 秒(两端各 halo_sec), 丢弃两端 halo 帧,
    拼接后 trim 到 floor(S/1920) 帧, 与整段 encode 逐帧对齐。首块前端不丢(歌曲开头
    无前文, 与整段编码行为一致)。整段能放下(<=chunk_sec)则直接 encode。

    float32 整首峰值 ~34GB 放不进 24GB; 分块后每块(~30s)峰值 ~4-5GB。
    bf16 虽省内存但 latent 有 26.6% 相对误差(实测), 不可用于 FSQ 目标, 故坚持 fp32 分块。
    """
    sr = SR
    chunk_samples = int(round(chunk_sec * sr))
    halo_samples = int(round(halo_sec * sr))
    hop_samples = chunk_samples - 2 * halo_samples
    halo_frames = int(round(halo_samples / DOWNSAMPLE))
    chunk_frames = chunk_samples // DOWNSAMPLE  # 整块编码出的帧数

    S = wav.shape[-1]
    total_frames = S // DOWNSAMPLE  # 与整段 encode 的 floor(N/1920) 一致

    if S <= chunk_samples:
        return encode(wav, vae, dtype)[:total_frames]

    parts = []
    start = 0
    first = True
    while start < S:
        chunk = wav[:, start:start + chunk_samples]
        cur_len = chunk.shape[-1]
        if cur_len < chunk_samples:
            chunk = torch.nn.functional.pad(chunk, (0, chunk_samples - cur_len))
        lat = encode(chunk, vae, dtype)  # [chunk_frames, 64]
        lo = 0 if first else halo_frames
        hi = lat.shape[0] - halo_frames
        parts.append(lat[lo:hi])
        start += hop_samples
        first = False
    return torch.cat(parts, dim=0)[:total_frames]


def decode(lat, vae, dtype: torch.dtype = torch.float32):
    """lat [T,64] -> wav [2,S]。"""
    dev = _device(vae)
    z = lat.to(device=dev).transpose(0, 1).unsqueeze(0)  # [1, 64, T]
    with torch.inference_mode():
        out = vae.decode(z.to(dtype=dtype)).sample
    return out[0].float().cpu()  # [2, S]


def decode_chunked(lat, vae, dtype: torch.dtype = torch.float32,
                   chunk_frames: int = 750, halo_frames: int = 25):
    """lat [T,64] -> wav [2,S], 分块解码避免长音频 OOM(与 encode_chunked 对称)。

    每块 chunk_frames 帧(30s@25Hz), 两端各丢 halo_frames 帧(1s)的 overlap, 拼接后
    trim 到 T*DOWNSAMPLE 样本。首块前端不丢。块 <= chunk_frames 直接 decode。

    解码器与编码器一样有长度相关的 GroupNorm, 但每块同长(750), 跨块归一化一致,
    无边界不连续; 与整段 decode 仅有 ~1% 量级整体差异(听感无关)。
    """
    T = lat.shape[0]
    if T <= chunk_frames:
        return decode(lat, vae, dtype)

    hop = chunk_frames - 2 * halo_frames
    halo_samples = halo_frames * DOWNSAMPLE
    parts = []
    start = 0
    first = True
    while start < T:
        chunk = lat[start:start + chunk_frames]
        if chunk.shape[0] < chunk_frames:
            chunk = torch.nn.functional.pad(chunk, (0, 0, 0, chunk_frames - chunk.shape[0]))
        w = decode(chunk, vae, dtype)          # [2, chunk_frames*1920]
        lo = 0 if first else halo_samples
        hi = w.shape[-1] - halo_samples
        parts.append(w[:, lo:hi])
        start += hop
        first = False
    return torch.cat(parts, dim=1)[:, :T * DOWNSAMPLE]


def notch_filter(wav, freqs=(250.0, 500.0), sr=SR, q=30.0):
    """去掉 VAE 解码器的固定载波伪影(250Hz = 10×25Hz 及其谐波)。

    模型预测的 latent 偏离训练流形时, VAE(AutoencoderOobleck) 解码器会在 250Hz
    (=48000/192) 起振产生纯音"嗡嗡声", 谐波在 500/750/1000Hz(即听感"多个八度的B")。
    本函数用 scipy iirnotch 级联(高 Q 窄带)只切这些纯音, 不伤邻近真实内容。

    wav: [2,S] torch(48kHz 立体声) 或 numpy [S]/[2,S]。返回同类型/形状/设备。
    freqs: 要切的频率(Hz), 默认 (250, 500)。q: 陷波品质因数(越大越窄)。
    """
    from scipy.signal import iirnotch, sosfilt

    is_torch = isinstance(wav, torch.Tensor)
    x = wav.float().cpu().numpy() if is_torch else np.asarray(wav, dtype=np.float32)
    sos = [np.concatenate(iirnotch(f0, q, sr)) for f0 in freqs]  # 每节 [b0,b1,b2,1,a1,a2]
    y = sosfilt(np.stack(sos), x, axis=-1)
    if is_torch:
        return torch.from_numpy(y).to(device=wav.device, dtype=wav.dtype)
    return y


def compute_scale(lats, dtype: torch.dtype = torch.float32):
    """从 latent 算全局每维 scale [64]。

    lats: (T,64) 或 [(T,64), ...] 的列表。per-dim abs-max(与 fsq_roundtrip 一致),
    极值只吃掉少数 bin, VAE 对此稳健。异常值敏感可用 percentile, 但需先 collect 全部。
    """
    if isinstance(lats, (list, tuple)):
        lats = torch.cat([t.float() for t in lats], dim=0)
    lats = lats.float()
    return lats.abs().amax(dim=0).clamp(min=1e-6)  # [64]


def fsq_encode(lat, scale, levels: int):
    """lat [T,64], scale [64], levels(奇数) -> codes [T,64] uint8。"""
    assert levels >= 3 and levels % 2 == 1, "FSQ levels 须为 >=3 的奇数"
    scale = scale.to(lat.device)
    z_norm = (lat.float() / scale[None, :]).clamp(-1.0, 1.0)
    L = float(levels)
    q = torch.round((z_norm + 1.0) * (L - 1.0) / 2.0).clamp(0.0, L - 1.0)
    return q.to(torch.uint8)


def fsq_decode(codes, scale, levels: int):
    """codes [T,64] uint8/int -> latent [T,64] float32。"""
    L = float(levels)
    q = codes.to(torch.float32)
    z_norm_hat = 2.0 * q / (L - 1.0) - 1.0
    return z_norm_hat * scale.to(z_norm_hat.device)[None, :]


def load_scale(path):
    """加载全局 scale [64], 返回 torch float32 tensor。"""
    return torch.from_numpy(np.load(path)).float()
