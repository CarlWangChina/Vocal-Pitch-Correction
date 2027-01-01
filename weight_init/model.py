#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""audio_align_ace_rvq 模型: 输出 ACE-Step VAE latent 的 RVQ 码(16 层 x 2048, 64 维 @25Hz)。

与 FSQ 版(audio_align_ace/model.py)的差别:
  - 目标从"64 个 FSQ 头(每头 L 类)"改成"Q 个 RVQ 头(每头 V 类)"。
  - code_embed = Embedding(V, d) 供 Q 层共享(同老 mel 模型), RVQ 码加回 encoder 输入:
    enc_in += code_embed_sum(codes_ts) + code_embed_sum(codes_ot)。
  - 反量化 dequantize 用学出的 RVQ 码本(逐层码字求和), 输出 64 维连续 latent 交 VAE 解码。
    码本从真实 latent 学出, 任何码都映回 near-on-manifold latent, 治 250Hz drone。
  - 保留离散 f0 头(257 bins, 与 FSQ 码一起自回归生成)。

transformer 主体从 audio_align_ace_melf0 热启动(feat 1638 + f0 头完全对齐, 只换
code_embed 与输出头)。旋转编码/掩码语义与 FsqAlignModel 完全一致(正确掩码, 见
memory audio-align-causal-mask-bug)。
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp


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
class RvqAlignConfig:
    d_model: int = 768
    n_head: int = 12
    n_enc_layers: int = 8
    n_dec_layers: int = 8
    d_ff: int = 3072
    dropout: float = 0.1

    ppg_dim: int = 1280
    vec_dim: int = 256
    mel_dim: int = 100         # 输入逐帧频谱包络(log-mel)维数

    latent_dim: int = 64       # VAE latent 维数(RVQ 码字维数)
    num_quantizers: int = 16   # RVQ 残差层数 Q
    codebook_size: int = 2048  # 每层码字数 V
    f0_bins: int = 257         # f0 输出头类别数(0=unvoiced + 256 voiced)

    grad_checkpoint: bool = True   # 梯度检查点: 重算 attention/FF, 省显存放大批量

    rope_base: float = 10000.0
    max_seq_len: int = 8192

    rvq_codebook_path: str = ""   # RVQ 码本 npy(空则用同目录 rvq_codebook.npy)

    @property
    def feat_dim(self) -> int:
        return self.ppg_dim + self.vec_dim + 2 + self.mel_dim

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head


class RvqAlignModel(nn.Module):
    """输入 timeshift/outtune 连续特征 + RVQ 码, 输出 ori 的 RVQ 码(16 层) + f0。"""

    def __init__(self, cfg: RvqAlignConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        Q = cfg.num_quantizers
        V = cfg.codebook_size

        self.rope = RotaryEmbedding(cfg.head_dim, cfg.max_seq_len, cfg.rope_base)
        self.ts_feat_proj = nn.Linear(cfg.feat_dim, d, bias=False)
        self.ot_feat_proj = nn.Linear(cfg.feat_dim, d, bias=False)

        # decoder 自回归输入: 上一帧 RVQ 码 embedding 之和(Q 层共享一张表)
        # + 上一帧 f0 bin embedding(f0 与 RVQ 码一起自回归生成)
        self.code_embed = nn.Embedding(V, d)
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

        # 输出头: 每层一个 V 类分布 + f0 离散头(C 类)
        self.rvq_heads = nn.ModuleList(nn.Linear(d, V) for _ in range(Q))
        self.f0_head = nn.Linear(d, cfg.f0_bins)
        # 补偿①辅助头: 回归 ts/ot 槽相对 ori 的帧偏移(诊断仪表, 见 train_stream)
        self.shift_head = nn.Linear(d, 2)

        # RVQ 码本(仅反量化用, 不进 checkpoint)
        self.register_buffer("codebook", self._load_codebook(cfg), persistent=False)

        self._init_weights()

    def _load_codebook(self, cfg):
        path = cfg.rvq_codebook_path
        if not path:
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rvq_codebook.npy")
        return torch.from_numpy(np.load(path)).float()   # (Q, V, latent_dim)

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
        """codes (B, T, Q) -> (B, T, d): 逐层查表后求和。"""
        emb = self.code_embed(codes.long())
        return emb.sum(dim=2)

    def dequantize(self, codes):
        """codes (B, T, Q) -> latent (B, T, D): 逐层码字求和。"""
        cb = self.codebook
        B, T, Q = codes.shape
        lat = torch.zeros(B, T, cb.shape[-1], device=codes.device, dtype=cb.dtype)
        for q in range(Q):
            lat = lat + cb[q][codes[:, :, q].long()]
        return lat

    def _project(self, lat):
        """(B,T,D) -> codes (B,T,Q): 逐层残差最近码字(贪心, 同 rvq_encode 的语义)。"""
        cb = self.codebook
        codes = torch.zeros(lat.shape[0], lat.shape[1], cb.shape[0],
                            dtype=torch.long, device=lat.device)
        r = lat
        for q in range(cb.shape[0]):
            idx = torch.cdist(r, cb[q]).argmin(dim=-1)                     # (B,T)
            codes[:, :, q] = idx
            r = r - cb[q][idx]
        return codes

    def _hidden(self, feat_ts, feat_ot, codes_ts, codes_ot, codes_ori, f0_bins_ori,
                enc_padding_mask=None, dec_padding_mask=None):
        """encoder+decoder 前向, 返回 decoder 末层 norm 输出 h (B,T,d)。"""
        B, T, _ = feat_ts.shape
        d = self.cfg.d_model

        enc_in = (self.ts_feat_proj(feat_ts) + self.ot_feat_proj(feat_ot)
                  + self._code_embed_sum(codes_ts) + self._code_embed_sum(codes_ot))
        for layer in self.enc_layers:
            if self.cfg.grad_checkpoint and self.training:
                enc_in = cp.checkpoint(layer, enc_in, enc_padding_mask, use_reentrant=False)
            else:
                enc_in = layer(enc_in, key_padding_mask=enc_padding_mask)
        memory = self.enc_norm(enc_in)

        dec_in = torch.zeros(B, T, d, device=feat_ts.device, dtype=feat_ts.dtype)
        dec_in[:, 0] = self.bos
        if T > 1:
            dec_in[:, 1:] = (self._code_embed_sum(codes_ori[:, :-1])
                             + self.f0_embed(f0_bins_ori[:, :-1].long()))

        for layer in self.dec_layers:
            if self.cfg.grad_checkpoint and self.training:
                dec_in = cp.checkpoint(layer, dec_in, memory, dec_padding_mask, enc_padding_mask,
                                       use_reentrant=False)
            else:
                dec_in = layer(dec_in, memory,
                               tgt_key_padding_mask=dec_padding_mask,
                               memory_key_padding_mask=enc_padding_mask)
        return self.dec_norm(dec_in)

    def _hidden_enc(self, feat_ts, feat_ot, codes_ts, codes_ot, codes_ori,
                    f0_bins_ori, enc_padding_mask=None, dec_padding_mask=None):
        """同 _hidden, 但额外返回 encoder 输出 memory (B,T,d) —— shift_head 用。"""
        B, T, _ = feat_ts.shape
        d = self.cfg.d_model
        enc_in = (self.ts_feat_proj(feat_ts) + self.ot_feat_proj(feat_ot)
                  + self._code_embed_sum(codes_ts) + self._code_embed_sum(codes_ot))
        for layer in self.enc_layers:
            if self.cfg.grad_checkpoint and self.training:
                enc_in = cp.checkpoint(layer, enc_in, enc_padding_mask, use_reentrant=False)
            else:
                enc_in = layer(enc_in, key_padding_mask=enc_padding_mask)
        memory = self.enc_norm(enc_in)
        h = self._hidden(feat_ts, feat_ot, codes_ts, codes_ot, codes_ori,
                         f0_bins_ori, enc_padding_mask, dec_padding_mask)
        return h, memory

    def shift_logits(self, memory, enc_padding_mask=None):
        """encoder 池化(忽略 padding) -> (B,2) 帧偏移预测(25Hz)。"""
        if enc_padding_mask is not None:
            keep = (~enc_padding_mask).float().unsqueeze(-1)      # (B,T,1)
            pooled = (memory * keep).sum(1) / keep.sum(1).clamp(min=1.0)
        else:
            pooled = memory.mean(dim=1)
        return self.shift_head(pooled)

    def forward(self, feat_ts, feat_ot, codes_ts, codes_ot, codes_ori, f0_bins_ori,
                enc_padding_mask=None, dec_padding_mask=None):
        """返回 (rvq_logits (B,T,Q,V), f0_logits (B,T,C))。

        codes_ts/codes_ot/codes_ori: (B,T,Q) int; f0_bins_ori: (B,T) int。teacher forcing。
        注意: 训练/评测应改用 _hidden() + 逐头算 CE(见 train.py), 避免物化 (B,T,Q,V)
        的 ~4GB 张量及其梯度导致 OOM。forward 保留供 generate/冒烟等需要堆叠 logits 的场景。
        """
        h = self._hidden(feat_ts, feat_ot, codes_ts, codes_ot, codes_ori, f0_bins_ori,
                         enc_padding_mask, dec_padding_mask)
        rvq_logits = torch.stack([head(h) for head in self.rvq_heads], dim=2)  # (B,T,Q,V)
        f0_logits = self.f0_head(h)                                            # (B,T,C)
        return rvq_logits, f0_logits

    @torch.no_grad()
    def generate(self, feat_ts, feat_ot, codes_ts, codes_ot, max_len=None,
                 readout: str = "hard", feedback: str = "hard"):
        """KV-cache 自回归: 返回 (codes (B,T,Q), f0_bins (B,T), latent (B,T,D))。

        readout(最终 latent 怎么从 logits 读出, 8 首×750 帧实测见 soft_decode_test.py):
          hard  每层 argmax 码字再反量化(旧行为; 输出能量是目标的 1.7 倍, 余弦 0.715)
          soft  每层用整个分布做期望 Σp·cb(余弦 0.837, latent SNR 0.91->5.30dB)
          proj  soft 再逐层投影回最近码字(on-manifold 保证保留, 余弦只掉 0.004)
        feedback(自回归环路每步喂回什么):
          hard  喂 argmax 码(与训练 teacher forcing 同语义; 上面实测数字都是这个组合)
          soft  喂期望 embedding Σp·code_embed(未验证, 会改变环路动力学)
        注意 readout="soft" 时返回的 codes 仍是 AR 的 argmax 码; "proj" 时是投影后的码。
        """
        B, T_enc, _ = feat_ts.shape
        d = self.cfg.d_model
        Q = self.cfg.num_quantizers
        H = self.cfg.n_head
        hd = d // H
        dev = feat_ts.device

        enc_in = (self.ts_feat_proj(feat_ts) + self.ot_feat_proj(feat_ot)
                  + self._code_embed_sum(codes_ts) + self._code_embed_sum(codes_ot))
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
        codes = torch.zeros(B, T_out, Q, dtype=torch.long, device=dev)
        f0_bins = torch.zeros(B, T_out, dtype=torch.long, device=dev)
        # soft/proj 读出要用全部步的 logits(B=1,T=750,Q=16,V=2048 才 98MB, 无压力)
        logits_hist = torch.zeros(B, T_out, Q, self.cfg.codebook_size,
                                  device=dev, dtype=torch.float32)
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

            h = self.dec_norm(x)[:, 0]                                     # (B, d)
            logits = torch.stack([head(h) for head in self.rvq_heads], dim=1)  # (B, Q, V)
            logits_hist[:, t] = logits.float()
            c = logits.argmax(dim=-1)                                      # (B, Q)
            f0 = self.f0_head(h).argmax(dim=-1)                            # (B,)
            codes[:, t] = c
            f0_bins[:, t] = f0
            if feedback == "soft":                                         # 未验证: 喂期望 embedding
                P_t = torch.softmax(logits.float(), dim=-1)                # (B, Q, V)
                x = (P_t @ self.code_embed.weight).sum(dim=1, keepdim=True) \
                    + self.f0_embed(f0[:, None])
            else:                                                          # 喂 argmax 码(=训练语义, 已验证)
                x = self._code_embed_sum(c[:, None]) + self.f0_embed(f0[:, None])

        if readout == "hard":
            latent = self.dequantize(codes)                                # 旧行为
        else:
            P = torch.softmax(logits_hist, dim=-1)                         # (B,T,Q,V)
            cb = self.codebook.to(P.dtype)                                 # (Q,V,D)
            latent = torch.einsum("btqv,qvd->btd", P, cb)                  # Σp·cb 期望读出
            if readout == "proj":
                codes = self._project(latent)
                latent = self.dequantize(codes)                            # 投回码本, on-manifold
        return codes, f0_bins, latent


def build_model(cfg: RvqAlignConfig) -> RvqAlignModel:
    return RvqAlignModel(cfg)


if __name__ == "__main__":
    torch.manual_seed(0)
    cfg = RvqAlignConfig(d_model=256, n_head=8, n_enc_layers=2, n_dec_layers=2, d_ff=1024,
                         latent_dim=8, num_quantizers=4, codebook_size=128,
                         rvq_codebook_path="/tmp/_rvq_cb_smoke.npy")
    np.save("/tmp/_rvq_cb_smoke.npy", np.random.randn(4, 128, 8).astype(np.float32))
    model = RvqAlignModel(cfg).cuda()
    B, T, Q = 2, 40, cfg.num_quantizers
    feat_ts = torch.randn(B, T, cfg.feat_dim, device="cuda")
    feat_ot = torch.randn(B, T, cfg.feat_dim, device="cuda")
    codes_ts = torch.randint(0, cfg.codebook_size, (B, T, Q), device="cuda")
    codes_ot = torch.randint(0, cfg.codebook_size, (B, T, Q), device="cuda")
    codes_ori = torch.randint(0, cfg.codebook_size, (B, T, Q), device="cuda")
    f0b = torch.randint(0, cfg.f0_bins, (B, T), device="cuda")
    lo, lo_f0 = model(feat_ts, feat_ot, codes_ts, codes_ot, codes_ori, f0b)
    print("rvq_logits", tuple(lo.shape), "f0_logits", tuple(lo_f0.shape))
    loss = F.cross_entropy(lo.reshape(-1, cfg.codebook_size), codes_ori.reshape(-1).long())
    loss.backward()
    print("loss", float(loss), "反向 OK")
    with torch.no_grad():
        codes_g, f0_g, lat = model.generate(feat_ts, feat_ot, codes_ts, codes_ot)
    print("generate codes", tuple(codes_g.shape), "f0", tuple(f0_g.shape), "latent", tuple(lat.shape))
    print("参数量 %.1fM" % (sum(p.numel() for p in model.parameters()) / 1e6))
