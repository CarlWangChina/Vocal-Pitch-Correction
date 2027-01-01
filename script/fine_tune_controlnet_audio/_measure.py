#!/usr/bin/env python3
"""临时：打印冻结 DiT 与 ControlNet 分支的参数量，用于估算显存。"""
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from acestep.training_v2.model_loader import load_decoder_for_training  # noqa: E402
from controlnet import AceStepAudioControlNet  # noqa: E402


def cnt(m):
    return sum(p.numel() for p in m.parameters())


def cnt_tr(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def gb(n, bytes_per=2):
    return n * bytes_per / (1024 ** 3)


m = load_decoder_for_training(str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/models/ace-step", "turbo", "cuda:0", "bf16")
dec = m.decoder
cn = AceStepAudioControlNet(dec, control_dim=64)

n_dec = cnt(dec)
n_cn = cnt(cn)
n_tr = cnt_tr(cn)
n_layers = cnt(cn.controlnet_layers)
n_zero = cnt(cn.zero_convs)
n_proj = cnt(cn.control_proj_in)

print(f"冻结 decoder 参数量     : {n_dec:,}  (~{gb(n_dec):.2f} GiB bf16)")
print(f"ControlNet 分支总参数   : {n_cn:,}  (~{gb(n_cn):.2f} GiB bf16)")
print(f"  其中 controlnet_layers: {n_layers:,}")
print(f"  其中 zero_convs       : {n_zero:,}")
print(f"  其中 control_proj_in  : {n_proj:,}")
print(f"可训练参数（optimizer 管理）: {n_tr:,}")
print()
print("AdamW 状态估算（fp32 master + m + v，各 4 字节/参数）:")
print(f"  optimizer state ~= {n_tr * 4 * 3 / (1024**3):.2f} GiB")
print(f"  冻结模型 bf16   ~= {gb(n_dec):.2f} GiB")
print(f"  分支 bf16       ~= {gb(n_cn):.2f} GiB")
print(f"  合计（不含激活/梯度）~= {(n_tr * 4 * 3 + n_dec * 2 + n_cn * 2) / (1024**3):.2f} GiB")
