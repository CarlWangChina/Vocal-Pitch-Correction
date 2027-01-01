#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Mimi (kyutai/mimi) RVQ 编解码封装。

为什么不是 MiniMax Music 3 的 RVQ:
    MiniMax-Music3 仓库发布的是生成侧全套(condition_encoder / language_model /
    rvq_depth_decoder / transformer / vocoder / flowmatching_vae.pth / dav.pth),
    **没有 audio -> RVQ 的 encoder**。rvq_depth_decoder 是从 global LLM 的
    hidden state 预测第 2~8 层码本的生成组件, dav.pth 是 Flow-VAE(连续 64 维
    latent, 无 quantizer)。也就是说那套 25Hz RVQ 只能生成不能分析, 无法把已有
    波形编码成码, 对本任务不可用。

Mimi 的规格(models/mimi/config.json):
    24kHz 单声道, 帧率 12.5Hz(hop=1920), 共 32 层 RVQ, 取前 8 层(第 1 层语义 +
    7 层声学), 每层码本 2048。滑窗注意力 sliding_window=250 帧(=20s), 因果卷积。

分块编码:
    整段编码 7 分钟音频峰值显存 5.6GB, 分块(120s)只要 2.0GB 且更快。因为是**因果**
    卷积 + 滑窗注意力, 左侧给足 warmup 上下文后分块结果就与整段基本一致:
    实测 7 分钟音频整段 vs 分块码一致率 99.53%(第 0 层语义码 99.9%), warmup 从
    24s 加到 48s 没有进一步改善 —— 剩下的差异是数值噪声, 不是上下文不够。
    作为对照, fp16 vs fp32 的差异是 1.87%, 比分块大得多, 所以默认用 fp32。
    分块边界一律取 hop 的整数倍, 保证帧对齐; 编码后把 warmup 段的帧丢掉。
"""

import numpy as np
import torch

MIMI_SAMPLE_RATE = 24000
MIMI_FRAME_RATE = 12.5
MIMI_HOP = 1920  # 24000 / 12.5
MIMI_CODEBOOK_SIZE = 2048


class MimiCodec:
    """常驻显存的 Mimi 编解码器。"""

    def __init__(self, model_dir, device="cuda", num_quantizers=8,
                 half=False, chunk_s=120.0, warmup_s=24.0):
        from transformers import MimiModel

        self.device = torch.device(device)
        self.num_quantizers = num_quantizers
        self.dtype = torch.float16 if (half and self.device.type == "cuda") else torch.float32

        model = MimiModel.from_pretrained(str(model_dir))
        self.model = model.to(device=self.device, dtype=self.dtype).eval()

        cfg = self.model.config
        if int(cfg.sampling_rate) != MIMI_SAMPLE_RATE or float(cfg.frame_rate) != MIMI_FRAME_RATE:
            raise RuntimeError(
                f"Mimi 规格与预期不符: sr={cfg.sampling_rate} frame_rate={cfg.frame_rate}")
        if num_quantizers > cfg.num_quantizers:
            raise ValueError(f"num_quantizers={num_quantizers} 超过模型的 {cfg.num_quantizers}")

        # 分块与 warmup 都对齐到 hop 整数倍
        self.chunk = max(1, int(chunk_s * MIMI_SAMPLE_RATE) // MIMI_HOP) * MIMI_HOP
        self.warmup = max(0, int(warmup_s * MIMI_SAMPLE_RATE) // MIMI_HOP) * MIMI_HOP
        if chunk_s <= 0:
            self.chunk = None  # 不分块

    # ----------------------------------------------------------------- #
    @property
    def sample_rate(self):
        return MIMI_SAMPLE_RATE

    @property
    def frame_rate(self):
        return MIMI_FRAME_RATE

    # ----------------------------------------------------------------- #
    @torch.no_grad()
    def _encode_seg(self, seg):
        """seg: (n,) float32 -> codes (Q, t) int64 tensor(cpu)"""
        x = torch.from_numpy(seg).to(device=self.device, dtype=self.dtype)
        x = x[None, None, :]  # (B=1, C=1, L)
        out = self.model.encode(x, num_quantizers=self.num_quantizers)
        codes = out.audio_codes if hasattr(out, "audio_codes") else out[0]
        return codes[0].cpu()

    @torch.no_grad()
    def encode(self, wav24):
        """把 24kHz 单声道波形编码成 RVQ 码。

        参数: wav24 (n,) float32, 取值范围 [-1, 1]
        返回: codes (Q, T) int16, T = ceil(n / 1920)
        """
        wav24 = np.ascontiguousarray(np.asarray(wav24, dtype=np.float32).reshape(-1))
        n = wav24.shape[0]
        if n == 0:
            return np.zeros((self.num_quantizers, 0), dtype=np.int16)

        # 补齐到 hop 整数倍, 帧数就是确定的 ceil(n / hop)
        n_frames = int(np.ceil(n / MIMI_HOP))
        total = n_frames * MIMI_HOP
        if total > n:
            wav24 = np.pad(wav24, (0, total - n))

        if self.chunk is None:
            codes = self._encode_seg(wav24)
        else:
            pieces = []
            pos = 0
            while pos < total:
                s = max(0, pos - self.warmup)
                e = min(total, pos + self.chunk)
                seg_codes = self._encode_seg(wav24[s:e])
                drop = (pos - s) // MIMI_HOP  # 丢掉 warmup 段
                pieces.append(seg_codes[:, drop:])
                pos = e
            codes = torch.cat(pieces, dim=1)

        codes = codes.numpy()
        # 编码器对末尾的处理可能差一帧, 统一裁/补到理论帧数
        if codes.shape[1] > n_frames:
            codes = codes[:, :n_frames]
        elif codes.shape[1] < n_frames:
            pad = np.repeat(codes[:, -1:], n_frames - codes.shape[1], axis=1)
            codes = np.concatenate([codes, pad], axis=1)

        if codes.max(initial=0) >= MIMI_CODEBOOK_SIZE:
            raise RuntimeError("Mimi 码超出码本范围, 模型或参数不对")
        return codes.astype(np.int16)

    # ----------------------------------------------------------------- #
    @torch.no_grad()
    def decode(self, codes):
        """codes (Q, T) -> 24kHz 单声道波形 (n,) float32。只用于自检/试听。"""
        c = torch.as_tensor(np.asarray(codes), dtype=torch.long, device=self.device)[None]
        out = self.model.decode(c)
        wav = out.audio_values if hasattr(out, "audio_values") else out[0]
        return wav[0, 0].float().cpu().numpy()
