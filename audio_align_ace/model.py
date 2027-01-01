#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""audio_align_ace 模型: 输出 ACE-Step VAE latent 的 FSQ 码(64 维 @ 25Hz)。

与 mel 版(audio_align_mel)的区别:
  - 目标从"8 层 mel RVQ + f0"改成"64 个 FSQ 头(每头 L 类)"。
  - 去掉 f0 输出头与 f0_in_proj: 音高已完整编码在 VAE latent 里, 模型只学离散码分类,
    从根上消除 f0 drift。自回归环里也不再有 f0 项。
  - 反量化 dequantize 用全局 fsq_scale(不再用 mel 码本), 输出是 64 维连续 latent,
    交给 VAE decoder 声码成 48kHz 立体声。
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    return torch.cat([-x2, x1], dim=-1)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_len: int = 8192, base: float = 10000.0):
        super().__init__()
        self.head_dim = head_dim
        self.max_len = max_len
        self.base = base
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        t = torch.arange(max_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, q, k, q_pos=None, k_pos=None):
        Tq, Tk = q.shape[2], k.shape[2]
        if q_pos is None:
            q_pos = torch.arange(Tq, device=q.device)
        if k_pos is None:
            k_pos = torch.arange(Tk, device=k.device)
        cos_q = self.cos_cached[q_pos].to(q.dtype)[None, None]
        sin_q = self.sin_cached[q_pos].to(q.dtype)[None, None]
        cos_k = self.cos_cached[k_pos].to(k.dtype)[None, None]
        sin_k = self.sin_cached[k_pos].to(k.dtype)[None, None]
        q = q * cos_q + rotate_half(q) * sin_q
        k = k * cos_k + rotate_half(k) * sin_k
        return q, k

    def apply(self, x, pos):
        cos = self.cos_cached[pos].to(x.dtype)[None, None]
        sin = self.sin_cached[pos].to(x.dtype)[None, None]
        return x * cos + rotate_half(x) * sin


class RotaryMultiheadAttention(nn.Module):
    def __init__(self, d_model: int, n_head: int, rope: RotaryEmbedding, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_head == 0
        self.d_model = d_model
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.rope = rope
        self.dropout = dropout
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, query, key, value,
                key_padding_mask=None, attn_mask=None, is_causal=False, need_weights=False):
        B, Tq, _ = query.shape
        Tk = key.shape[1]
        q = self.q_proj(query).view(B, Tq, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(B, Tk, self.n_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(B, Tk, self.n_head, self.head_dim).transpose(1, 2)
        q, k = self.rope(q, k)
        dropout_p = self.dropout if self.training else 0.0
        mask = None
        if attn_mask is not None:
            am = attn_mask.bool() if attn_mask.dtype != torch.bool else attn_mask
            mask = am[None, None].expand(B, self.n_head, Tq, Tk)
        if key_padding_mask is not None:
            kpm = key_padding_mask[:, None, None, :].expand(B, self.n_head, Tq, Tk)
            mask = kpm if mask is None else (mask | kpm)
        if is_causal and mask is None:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=dropout_p)
        else:
            if is_causal:
                causal = torch.triu(torch.ones(Tq, Tk, device=query.device, dtype=torch.bool), diagonal=1)
                causal = causal[None, None].expand(B, self.n_head, Tq, Tk)
                mask = causal if mask is None else (causal | mask)
            if mask is not None:
                mask = ~mask
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout_p)
        out = out.transpose(1, 2).contiguous().view(B, Tq, self.d_model)
        return self.out_proj(out), None


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_ff, d_model), nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_head, d_ff, rope, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = RotaryMultiheadAttention(d_model, n_head, rope, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, key_padding_mask=None):
        h = self.norm1(x)
        h, _ = self.self_attn(h, h, h, key_padding_mask=key_padding_mask)
        x = x + self.dropout(h)
        x = x + self.ff(self.norm2(x))
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_head, d_ff, rope, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = RotaryMultiheadAttention(d_model, n_head, rope, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = RotaryMultiheadAttention(d_model, n_head, rope, dropout)
        self.norm3 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, memory, tgt_key_padding_mask=None, memory_key_padding_mask=None):
        h = self.norm1(x)
        h, _ = self.self_attn(h, h, h, key_padding_mask=tgt_key_padding_mask, is_causal=True)
        x = x + self.dropout(h)
        h = self.norm2(x)
        h, _ = self.cross_attn(h, memory, memory, key_padding_mask=memory_key_padding_mask)
        x = x + self.dropout(h)
        x = x + self.ff(self.norm3(x))
        return x


@dataclass
class FsqAlignConfig:
    d_model: int = 768
    n_head: int = 12
    n_enc_layers: int = 8
    n_dec_layers: int = 8
    d_ff: int = 3072
    dropout: float = 0.1

    ppg_dim: int = 1280
    vec_dim: int = 256
    mel_dim: int = 100         # 输入逐帧频谱包络(log-mel)维数

    latent_dim: int = 64       # VAE latent 维数(FSQ 头数)
    fsq_levels: int = 17       # FSQ 每维级数(奇数)
    f0_bins: int = 257         # f0 输出头类别数(0=unvoiced + N_F0_BINS voiced)

    rope_base: float = 10000.0
    max_seq_len: int = 8192

    fsq_scale_path: str = ""   # 全局 FSQ scale npy(空则用同目录 fsq_scale.npy)

    @property
    def feat_dim(self) -> int:
        return self.ppg_dim + self.vec_dim + 2 + self.mel_dim

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head


class FsqAlignModel(nn.Module):
    """输入 timeshift/outtune 连续特征, 输出 VAE latent 的 FSQ 离散码(64 头)。"""

    def __init__(self, cfg: FsqAlignConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        D = cfg.latent_dim
        L = cfg.fsq_levels

        self.rope = RotaryEmbedding(cfg.head_dim, cfg.max_seq_len, cfg.rope_base)
        self.ts_feat_proj = nn.Linear(cfg.feat_dim, d, bias=False)
        self.ot_feat_proj = nn.Linear(cfg.feat_dim, d, bias=False)

        # decoder 自回归输入: 上一帧 FSQ 码 embedding 之和(64 维共享一个 L-bin 表)
        # + 上一帧 f0 bin embedding(f0 与 FSQ 码一起自回归生成)
        self.code_embed = nn.Embedding(L, d)
        self.f0_embed = nn.Embedding(cfg.f0_bins, d)
        self.bos = nn.Parameter(torch.zeros(d))

        self.enc_layers = nn.ModuleList(
            EncoderLayer(d, cfg.n_head, cfg.d_ff, self.rope, cfg.dropout)
            for _ in range(cfg.n_enc_layers))
        self.dec_layers = nn.ModuleList(
            DecoderLayer(d, cfg.n_head, cfg.d_ff, self.rope, cfg.dropout)
            for _ in range(cfg.n_dec_layers))
        self.enc_norm = nn.LayerNorm(d)
        self.dec_norm = nn.LayerNorm(d)

        # 输出头: 每维一个 L 类分布 + f0 离散头(C 类, 与 FSQ 码一起自回归生成)
        self.fsq_heads = nn.ModuleList(nn.Linear(d, L) for _ in range(D))
        self.f0_head = nn.Linear(d, cfg.f0_bins)

        # 全局 FSQ scale(仅反量化用, 不进 checkpoint)
        self.register_buffer("fsq_scale", self._load_scale(cfg), persistent=False)

        self._init_weights()

    def _load_scale(self, cfg):
        path = cfg.fsq_scale_path
        if not path:
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fsq_scale.npy")
        return torch.from_numpy(np.load(path)).float()   # (latent_dim,)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
        nn.init.zeros_(self.bos)

    def _code_embed_sum(self, codes):
        """codes (B, T, D) -> (B, T, d): 逐维查表后求和。"""
        emb = self.code_embed(codes.long())
        return emb.sum(dim=2)

    def dequantize(self, codes):
        """codes (B, T, D) -> latent (B, T, D): bin -> [-1,1] -> ×scale。"""
        L = float(self.cfg.fsq_levels)
        q = codes.to(self.fsq_scale.dtype)
        z_norm_hat = 2.0 * q / (L - 1.0) - 1.0
        return z_norm_hat * self.fsq_scale[None, None, :].to(z_norm_hat.device)

    def soft_dequantize(self, logits, tau=1.0):
        """logits (B, T, D, L) -> 期望反量化 latent (B, T, D), 可微。

        softmax 加权 bin 中心(期望 bin), 随 CE 使 softmax 变尖而逼近硬量化。
        """
        L = float(self.cfg.fsq_levels)
        dev = logits.device
        bins = 2.0 * torch.arange(self.cfg.fsq_levels, device=dev, dtype=logits.dtype) / (L - 1.0) - 1.0
        probs = F.softmax(logits / tau, dim=-1)
        z_norm_hat = (probs * bins).sum(-1)                    # (B, T, D)
        return z_norm_hat * self.fsq_scale.to(dev)[None, None, :]

    def dequantize_ste(self, logits, tau=1.0):
        """硬量化 + 直通梯度(STE): 前向值 = dequantize(argmax(logits))(与推理一致),
        反向梯度按 soft 期望传。判别器假样本用, 避免判别器退化去学"是否在 17-bin 网格上"。"""
        hard = self.dequantize(logits.argmax(dim=-1))
        soft = self.soft_dequantize(logits, tau=tau)
        return hard + (soft - soft.detach())

    def forward(self, feat_ts, feat_ot, fsq_codes_ori, f0_bins_ori,
                enc_padding_mask=None, dec_padding_mask=None):
        """返回 (fsq_logits (B,T,D,L), f0_logits (B,T,C))。

        fsq_codes_ori: (B,T,D) int; f0_bins_ori: (B,T) int。二者都做 teacher forcing,
        f0 embedding 与 FSQ 码 embedding 一起喂回 decoder 输入, 自回归环里同步生成。
        """
        B, T, _ = feat_ts.shape
        d = self.cfg.d_model

        enc_in = self.ts_feat_proj(feat_ts) + self.ot_feat_proj(feat_ot)
        for layer in self.enc_layers:
            enc_in = layer(enc_in, key_padding_mask=enc_padding_mask)
        memory = self.enc_norm(enc_in)

        dec_in = torch.zeros(B, T, d, device=feat_ts.device, dtype=feat_ts.dtype)
        dec_in[:, 0] = self.bos
        if T > 1:
            dec_in[:, 1:] = (self._code_embed_sum(fsq_codes_ori[:, :-1])
                             + self.f0_embed(f0_bins_ori[:, :-1].long()))

        for layer in self.dec_layers:
            dec_in = layer(dec_in, memory,
                           tgt_key_padding_mask=dec_padding_mask,
                           memory_key_padding_mask=enc_padding_mask)
        h = self.dec_norm(dec_in)
        fsq_logits = torch.stack([head(h) for head in self.fsq_heads], dim=2)  # (B,T,D,L)
        f0_logits = self.f0_head(h)                                            # (B,T,C)
        return fsq_logits, f0_logits

    @torch.no_grad()
    def generate(self, feat_ts, feat_ot, max_len=None):
        """KV-cache 自回归: 返回 (codes (B,T,D), f0_bins (B,T), latent (B,T,D))。"""
        B, T_enc, _ = feat_ts.shape
        d = self.cfg.d_model
        D = self.cfg.latent_dim
        H = self.cfg.n_head
        hd = d // H
        dev = feat_ts.device

        enc_in = self.ts_feat_proj(feat_ts) + self.ot_feat_proj(feat_ot)
        for layer in self.enc_layers:
            enc_in = layer(enc_in)
        memory = self.enc_norm(enc_in)

        enc_pos = torch.arange(T_enc, device=dev)
        cross_kv = []
        for layer in self.dec_layers:
            ca = layer.cross_attn
            k = ca.k_proj(memory).view(B, T_enc, H, hd).transpose(1, 2)
            v = ca.v_proj(memory).view(B, T_enc, H, hd).transpose(1, 2)
            cross_kv.append((ca.rope.apply(k, enc_pos), v))

        n_layers = len(self.dec_layers)
        self_k = [None] * n_layers
        self_v = [None] * n_layers

        T_out = T_enc if max_len is None else min(int(max_len), T_enc)
        codes = torch.zeros(B, T_out, D, dtype=torch.long, device=dev)
        f0_bins = torch.zeros(B, T_out, dtype=torch.long, device=dev)
        x = self.bos.view(1, 1, d).expand(B, 1, d)

        for t in range(T_out):
            pos_t = torch.tensor([t], device=dev)
            for i, layer in enumerate(self.dec_layers):
                sa = layer.self_attn
                h = layer.norm1(x)
                q = sa.q_proj(h).view(B, 1, H, hd).transpose(1, 2)
                k = sa.k_proj(h).view(B, 1, H, hd).transpose(1, 2)
                v = sa.v_proj(h).view(B, 1, H, hd).transpose(1, 2)
                q = sa.rope.apply(q, pos_t)
                k = sa.rope.apply(k, pos_t)
                if self_k[i] is None:
                    self_k[i], self_v[i] = k, v
                else:
                    self_k[i] = torch.cat([self_k[i], k], dim=2)
                    self_v[i] = torch.cat([self_v[i], v], dim=2)
                o = F.scaled_dot_product_attention(q, self_k[i], self_v[i])
                o = o.transpose(1, 2).contiguous().view(B, 1, d)
                x = x + layer.dropout(sa.out_proj(o))

                ca = layer.cross_attn
                h = layer.norm2(x)
                q = ca.q_proj(h).view(B, 1, H, hd).transpose(1, 2)
                q = ca.rope.apply(q, pos_t)
                o = F.scaled_dot_product_attention(q, cross_kv[i][0], cross_kv[i][1])
                o = o.transpose(1, 2).contiguous().view(B, 1, d)
                x = x + layer.dropout(ca.out_proj(o))
                x = x + layer.ff(layer.norm3(x))

            h = self.dec_norm(x)[:, 0]                                   # (B, d)
            logits = torch.stack([head(h) for head in self.fsq_heads], dim=1)  # (B, D, L)
            c = logits.argmax(dim=-1)                                    # (B, D)
            f0 = self.f0_head(h).argmax(dim=-1)                          # (B,)
            codes[:, t] = c
            f0_bins[:, t] = f0
            x = self._code_embed_sum(c[:, None]) + self.f0_embed(f0[:, None])

        latent = self.dequantize(codes)
        return codes, f0_bins, latent


class LatentDiscriminator(nn.Module):
    """条件判别器: 区分 on-manifold VAE latent(反量化 GT) 与模型预测 latent。

    条件 = feat_ts(timeshift 特征, 音高正确, 25Hz 网格), 经 cond_proj 投影后沿通道维
    与 latent 拼接。判别器因此判别"给定音高上下文, 这个 latent 是否匹配", 而非仅
    "是否 on-manifold"——从根上解决 pitch-blind 判别器把 latent 拉向错误音高流形点
    (跑调) 的问题。用于打 250Hz drone: drone 是 decoder 对 off-manifold latent 的退化外推。
    输入 x (B, 64, T) + cond (B, T, cond_dim) @25Hz; HiFi-GAN 风格 1D conv + spectral norm。
    输出逐帧 logit (B, 1, T') 与中间特征列表(供 feature matching)。"""

    def __init__(self, latent_dim=64, cond_dim=1638, cond_proj=64, dims=(128, 256, 512, 512, 512)):
        super().__init__()
        self.cond_proj = nn.utils.spectral_norm(nn.Linear(cond_dim, cond_proj))
        self.convs = nn.ModuleList()
        prev = latent_dim + cond_proj
        for d in dims:
            self.convs.append(nn.utils.spectral_norm(
                nn.Conv1d(prev, d, kernel_size=5, stride=2, padding=2)))
            prev = d
        self.final = nn.utils.spectral_norm(nn.Conv1d(prev, 1, kernel_size=3, stride=1, padding=1))

    def forward(self, x, cond):
        c = self.cond_proj(cond).transpose(1, 2)               # (B, cond_proj, T)
        x = torch.cat([x, c], dim=1)                           # (B, latent_dim+cond_proj, T)
        feats = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.2)
            feats.append(x)
        out = self.final(x)                                    # (B, 1, T')
        return out, feats


def build_model(cfg: FsqAlignConfig) -> FsqAlignModel:
    return FsqAlignModel(cfg)


if __name__ == "__main__":
    torch.manual_seed(0)
    cfg = FsqAlignConfig(d_model=256, n_head=8, n_enc_layers=2, n_dec_layers=2, d_ff=1024,
                         latent_dim=8, fsq_levels=9,
                         fsq_scale_path="/tmp/_fsq_scale_smoke.npy")
    np.save("/tmp/_fsq_scale_smoke.npy", np.ones(8, dtype=np.float32))
    model = FsqAlignModel(cfg).cuda()
    B, T, D = 2, 40, cfg.latent_dim
    feat_ts = torch.randn(B, T, cfg.feat_dim, device="cuda")
    feat_ot = torch.randn(B, T, cfg.feat_dim, device="cuda")
    codes = torch.randint(0, cfg.fsq_levels, (B, T, D), device="cuda")
    f0b = torch.randint(0, cfg.f0_bins, (B, T), device="cuda")
    lo, lo_f0 = model(feat_ts, feat_ot, codes, f0b)
    print("fsq_logits", tuple(lo.shape), "f0_logits", tuple(lo_f0.shape))
    loss = F.cross_entropy(lo.reshape(-1, cfg.fsq_levels), codes.reshape(-1).long())
    loss.backward()
    print("loss", float(loss), "反向 OK")
    with torch.no_grad():
        codes_g, f0_g, lat = model.generate(feat_ts, feat_ot)
    print("generate codes", tuple(codes_g.shape), "f0", tuple(f0_g.shape), "latent", tuple(lat.shape))
    print("参数量 %.1fM" % (sum(p.numel() for p in model.parameters()) / 1e6))
