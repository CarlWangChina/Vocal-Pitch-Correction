#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PitchDiT: ACE-Step 1.5 turbo DiT trunk 热启动的 latent 修音模型。

== turbo 真实接口（读源码 + 权重实测得出，勿凭记忆改） ==
- proj_in: Conv1d(192→2048, k=2, s=2)，输入 = cat([context_latents(128), xt(64)])
- context_latents(128) = cat([src_latents(64), chunk_mask 广播到 64ch])
  （官方 trainer.py L470: "context_latents: [B, T, 128] - Source context"）
- encoder_hidden_states: (B, L, 2048)（condition_embedder = Linear(2048→2048)）
- DiT forward 末尾 hidden = norm(h)·(1+shift)+scale → proj_out → (B,T,64)
- VAE latent: (1,T,64) fp32 @25Hz（silence_latent.pt 实测 (1,15000,64)）

== 热启动边界 ==
- decoder.* 全部原样继承（含 proj_in —— 我们不通道手术，语义对位替换）:
    ctx 0-63   = flat_latent（原 src_latents 位，同为"源歌声 latent"）
    ctx 64-127 = chunk_mask 广播（原位同语义）
    128-191    = xt（噪声插值的目标 latent，不动）
- encoder/tokenizer/detokenizer 不加载；cross-attn 的 K/V 来自新训 F0Adapter
  （f0_pack 31 + flat 64 + mask 1 → MLP → 2048，帧率 25Hz 与 latent 对齐），
  过 DiT 自带的 condition_embedder（热启动权重）。
- f0 不进 conv 通道: 原通道 0-127 的 conv 权重是在"latent + 近常数 mask"上学的，
  塞高频 f0 会破坏热启动等价性。f0 注入只走 cross-attention（SVC 的成熟做法）。

== 流匹配约定（与 turbo/官方 trainer 完全一致） ==
- 训练: xt = t·noise + (1-t)·data; 目标 v = noise - data; MSE
- 采样: t: 1→0, Euler x ← x - v·dt; 最后一步 x0 = x - t·v
- 时间采样: 官方 turbo 训练用离散 shift=3 表（TURBO_SHIFT3_TIMESTEPS）;
  我们用连续 logit-normal（覆盖更密，含 turbo 表全部 8 个值附近），先训练侧验证。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

CTX_CH = 128        # flat 64 + mask_bcast 64
F0_PACK_CH = 31


@dataclass
class PitchDiTConfig:
    turbo_dir: str = ""
    d_model: int = 2048
    n_layers: int = 24
    patch_size: int = 2
    latent_dim: int = 64
    ctx_ch: int = CTX_CH
    enc_dim: int = 2048          # F0Adapter 输出 = DiT hidden_size
    f0_pack_ch: int = F0_PACK_CH
    p_flat_drop: float = 0.10
    p_f0_null: float = 0.05


class F0Adapter(nn.Module):
    """f0_pack(31) + flat_latent(64) + mask(1) → 逐帧条件嵌入 (B, T, 2048)。

    25Hz 帧率与 latent token 严格对齐（无池化），DiT cross-attn 每帧都能看到
    本帧的 f0 —— 保证修音的帧级精度。
    """

    def __init__(self, cfg: PitchDiTConfig):
        super().__init__()
        self.cfg = cfg
        d_in = cfg.f0_pack_ch + cfg.latent_dim + 1
        self.proj = nn.Linear(d_in, cfg.enc_dim)
        self.norm = nn.LayerNorm(cfg.enc_dim)
        self.pos = nn.Embedding(4096, cfg.enc_dim)   # 4096 帧 = 164s，留余量
        nn.init.normal_(self.pos.weight, std=0.02)

    def forward(self, f0_pack: torch.Tensor, flat_latent: torch.Tensor,
                mask: torch.Tensor) -> torch.Tensor:
        """f0_pack (B,T,31), flat_latent (B,T,64), mask (B,T) → (B,T,2048)"""
        x = torch.cat([f0_pack, flat_latent, mask[:, :, None].to(f0_pack.dtype)], dim=-1)
        h = self.proj(x)
        T = h.shape[1]
        pos = torch.arange(T, device=h.device)
        return self.norm(h + self.pos(pos)[None])


class PitchDiT(nn.Module):
    def __init__(self, cfg: PitchDiTConfig):
        super().__init__()
        self.cfg = cfg
        self.adapter = F0Adapter(cfg)
        self.decoder = None  # load_turbo_decoder() 填充

    # ---------------- loading ----------------
    def load_turbo_decoder(self, turbo_dir: str) -> None:
        """加载 turbo 权重到 AceStepDiTModel（decoder.* 全量继承，fp32）。"""
        tdir = Path(turbo_dir)
        import sys
        # modeling 文件模块级硬 import 了 acestep.models.common.dcw_correction，
        # 所以必须把 acestep_src 挂到 sys.path（turbo_dir 内的散文件副本不够）。
        # engine/../acestep_src = 本工程自带的源码副本。
        src_root = Path(__file__).resolve().parent.parent.parent / "acestep_src"
        if src_root.is_dir() and str(src_root) not in sys.path:
            sys.path.insert(0, str(src_root))
        if str(tdir) not in sys.path:
            sys.path.insert(0, str(tdir))
        try:
            from modeling_acestep_v15_turbo import AceStepDiTModel
            from configuration_acestep_v15 import AceStepConfig
        except ImportError:
            from acestep.models.turbo.modeling_acestep_v15_turbo import AceStepDiTModel
            from acestep.models.turbo.configuration_acestep_v15 import AceStepConfig

        cfg_dict = json.loads((tdir / "config.json").read_text())
        # 把 repo 内的 configuration/modeling 挂到 acestep.models.turbo 命名下亦可直接用
        ac = AceStepConfig(**{k: v for k, v in cfg_dict.items()
                              if k not in ("_class_name", "_diffusers_version",
                                           "architectures", "auto_map")})
        dit = AceStepDiTModel(ac)

        from safetensors.torch import load_file
        raw = load_file(str(tdir / "model.safetensors"))
        # 文件内含 ConditionGeneration 全家（encoder/tokenizer/detokenizer）。
        # 设计: 只取 decoder.*（DiT trunk），其余组件不加载（f0 走自训 F0Adapter）。
        norm = {k[len("decoder."):]: v for k, v in raw.items()
                if k.startswith("decoder.")}
        skipped = len(raw) - len(norm)
        missing, unexpected = dit.load_state_dict(norm, strict=False)
        unexpected = [k for k in unexpected if not k.startswith("_")]
        assert not unexpected, f"turbo 权重有未知键: {unexpected[:8]}"
        # rotary_emb 无权重（buffer），其余必须全覆盖
        real_missing = [k for k in missing if "rotary" not in k]
        assert not real_missing, f"turbo 权重缺键: {real_missing[:8]}"
        # P40 无 bf16: 全量转 fp32
        dit = dit.float()
        self.decoder = dit

    # ---------------- ctx 构建 ----------------
    @staticmethod
    def build_ctx(flat_latent: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """(B,T,64)+(B,T) → (B,T,128): [flat, mask 广播 64ch]。与 turbo 布局逐通道对位。"""
        m = mask[:, :, None].to(flat_latent.dtype).expand(-1, -1, 64)
        return torch.cat([flat_latent, m], dim=-1)

    # ---------------- forward ----------------
    def forward(self, x_t: torch.Tensor, t: torch.Tensor,
                flat_latent: torch.Tensor, f0_pack: torch.Tensor,
                mask: torch.Tensor):
        """训练/推理共用。x_t (B,T,64), t (B,), flat (B,T,64), f0_pack (B,T,31), mask (B,T)。

        mask=1 有效帧。返回预测速度场 (B,T,64)。
        """
        ctx = self.build_ctx(flat_latent, mask)          # (B,T,128)
        enc = self.adapter(f0_pack, flat_latent, mask)   # (B,T,2048)
        out = self.decoder(
            hidden_states=x_t,
            timestep=t,
            timestep_r=t,
            attention_mask=mask,
            encoder_hidden_states=enc,
            encoder_attention_mask=mask,
            context_latents=ctx,
        )
        return out[0] if isinstance(out, tuple) else out

    @torch.no_grad()
    def sample(self, flat_latent, f0_pack, mask, steps: int = 8, seed: int = 0,
               t_schedule=None):
        """Euler 采样。默认用 turbo 的 shift=3 离散表（与推理管线一致）。

        flat_latent (1,T,64)（单样本推理）; 返回 (1,T,64) 修好的 latent。
        """
        B, T, D = flat_latent.shape
        g = torch.Generator(device=flat_latent.device).manual_seed(seed)
        x = torch.randn(B, T, D, generator=g, device=flat_latent.device,
                        dtype=flat_latent.dtype)
        if t_schedule is None:
            t_schedule = [1.0, 0.9545454545454546, 0.9, 0.8333333333333334,
                          0.75, 0.6428571428571429, 0.5, 0.3]  # TURBO_SHIFT3
        sched = list(t_schedule)
        for i, t_cur in enumerate(sched):
            tt = torch.full((B,), float(t_cur), device=flat_latent.device,
                            dtype=flat_latent.dtype)
            v = self.forward(x, tt, flat_latent, f0_pack, mask)
            if i == len(sched) - 1:
                x = x - float(t_cur) * v          # 最后一步直接出 x0
            else:
                dt = float(t_cur) - float(sched[i + 1])
                x = x - dt * v
        return x


def build_model(cfg: PitchDiTConfig, turbo_dir: str) -> PitchDiT:
    m = PitchDiT(cfg)
    m.load_turbo_decoder(turbo_dir)
    return m
