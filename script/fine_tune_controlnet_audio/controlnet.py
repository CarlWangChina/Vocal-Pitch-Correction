#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ACE-Step DiT 的 ControlNet 分支（可训练，注入冻结主模型）。

对照 ControlNet 论文的结构：
  - 冻结主模型：``AceStepConditionGenerationModel``（decoder 的 24 个 ``AceStepDiTLayer`` 全部冻结）。
  - 可训练分支：``controlnet_layers`` —— 一份与冻结 decoder 结构相同的 ``AceStepDiTLayer`` 拷贝。
  - ``zero_convs``：每个 layer 一个零初始化 Linear 门，把分支输出加回冻结残差流。零初始化
    保证训练初始时主模型输出完全不变（恒等映射）。
  - ``control_proj_in``：把控制条件（VAE latent ``[B, T, control_dim]``）投影到 DiT hidden 维，
    并按 ``patch_size`` 下采样到 patch 分辨率，与冻结 ``proj_in`` 输出对齐。

注入方式：对冻结 decoder 的每个 DiT 层注册 forward hook，在冻结层输出之后加上
``zero_conv_i(controlnet_layer_i(frozen_input + control_emb))``。控制分支的输入 = 冻结层输入
（含 noisy latent + context）再叠加控制条件投影，符合 ControlNet「控制条件加到可训练拷贝的输入」的约定。

设计要点
--------
- 不修改 acestep 包源码：只在运行时对已加载的冻结模型注册 hook，forward 的 mask / RoPE /
  timestep embedding 逻辑完全复用冻结模型，零重复实现、零 mask 逻辑出错风险。
- 控制分支只在训练/验证前向里被调用（不参与自回归生成），因此始终以 use_cache=False、
  past_key_value=None 调用，避免与冻结层的 cache 互相污染。
- ``_control_emb`` 用普通属性暂存（非 buffer），不进入 optimizer / state_dict，避免被 DDP 追踪。
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class _Lambda(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return self.fn(x)


class ZeroConv(nn.Module):
    """零初始化的 1x1 卷积（等价于逐位置 Linear）—— ControlNet 门。

    训练初始时输出恒为 0，因此注入量为 0，主模型前向与无 ControlNet 时完全一致。
    """

    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim, dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


class AceStepAudioControlNet(nn.Module):
    """ACE-Step DiT 的 ControlNet 分支。

    Args:
        decoder: 冻结的 ``AceStepDiTModel``（提供 config / patch_size / layers 数量）。
        control_dim: 控制条件通道数（VAE latent 默认 64 = ``audio_acoustic_hidden_dim``）。
    """

    def __init__(self, decoder, control_dim: int = 64):
        super().__init__()
        self.control_dim = int(control_dim)
        self.patch_size = int(decoder.patch_size)
        hidden = int(decoder.config.hidden_size)

        # 控制条件投影：[B, T, control_dim] -> [B, T//patch, hidden]
        self.control_proj_in = nn.Sequential(
            _Lambda(lambda x: x.transpose(1, 2)),
            nn.Conv1d(
                control_dim,
                hidden,
                kernel_size=self.patch_size,
                stride=self.patch_size,
                padding=0,
            ),
            _Lambda(lambda x: x.transpose(1, 2)),
        )

        # 可训练的 DiT 层拷贝（结构与冻结 decoder.layers 一致）。
        # 用冻结层的真实类型，兼容 turbo/base/sft/xl 等不同 variant。
        layer_cls = type(decoder.layers[0])
        self.controlnet_layers = nn.ModuleList(
            [layer_cls(decoder.config, i) for i in range(len(decoder.layers))]
        )

        # 每个 layer 一个零初始化门
        self.zero_convs = nn.ModuleList([ZeroConv(hidden) for _ in decoder.layers])

        self._hooks: List = []
        self._control_emb: Optional[torch.Tensor] = None

    # ------------------------------------------------------------------
    # 控制条件暂存（每个 batch 前向调用一次 prepare，hook 期间读取）
    # ------------------------------------------------------------------

    def prepare(self, control_latents: torch.Tensor) -> None:
        """计算并暂存控制条件投影。必须在调用冻结模型 forward 之前调用。

        control_latents 形状 ``[B, T, control_dim]``，T 须与冻结输入 xt 的时间长度一致
        （两者都来自同一段歌词切片的对齐结果）。这里把 T pad 到 patch_size 倍数，保证
        与冻结 ``proj_in`` 输出的时间长度（ceil）严格一致。
        """
        T = control_latents.shape[1]
        if T % self.patch_size != 0:
            pad = self.patch_size - (T % self.patch_size)
            control_latents = F.pad(control_latents, (0, 0, 0, pad))
        self._control_emb = self.control_proj_in(control_latents)

    def clear(self) -> None:
        self._control_emb = None

    # ------------------------------------------------------------------
    # hook 注入
    # ------------------------------------------------------------------

    def _make_hook(self, idx: int):
        def hook(module, args, output):
            if self._control_emb is None:
                return output

            hidden = args[0]  # 冻结层输入 [B, Lp, hidden]
            ctrl_in = hidden + self._control_emb
            ctrl_out = self.controlnet_layers[idx](
                ctrl_in,   # hidden_states
                args[1],   # position_embeddings
                args[2],   # temb
                args[3],   # attention_mask
                args[4],   # position_ids
                None,      # past_key_value（分支不共享冻结层 cache）
                False,     # output_attentions
                False,     # use_cache
                None,      # cache_position
                args[9],   # encoder_hidden_states
                args[10],  # encoder_attention_mask
            )
            gated = self.zero_convs[idx](ctrl_out[0])
            return (output[0] + gated, *output[1:])

        return hook

    def attach(self, decoder_layers) -> None:
        """对冻结 decoder 的每个 DiT 层注册 forward hook。"""
        for i, layer in enumerate(decoder_layers):
            self._hooks.append(layer.register_forward_hook(self._make_hook(i)))

    def remove(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks = []


def controlnet_forward(model, controlnet: AceStepAudioControlNet, control_latents, **kwargs):
    """带 ControlNet 注入的冻结模型前向（等价 ``model.forward(**kwargs)`` + 注入）。

    - ``controlnet.prepare(control_latents)`` 暂存投影；
    - 调用 ``model.forward(**kwargs)`` 触发每层 hook 注入；
    - ``finally`` 里 clear，避免跨 batch 残留。
    """
    controlnet.prepare(control_latents)
    try:
        return model.forward(**kwargs)
    finally:
        controlnet.clear()
