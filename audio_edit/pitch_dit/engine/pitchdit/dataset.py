#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PitchDiT 训练数据集: 读取预编码 npz（ori_latent / flat_latent / f0_pack / conf）。

npz 契约（由 scripts/make_pairs.py 产出）:
  ori_latent  (T,64) float32   修好的 latent（= 训练目标 x0）
  flat_latent (T,64) float32   音高拍平重合成的 latent（条件）
  f0_pack     (T,31) float32   f0 特征（25Hz，f0_features.f0_pack_from_f0）
  chunk_mask  (T,)   float32   1=有效帧
  meta        json  {sid, sr, duration, f0_median}
窗口采样: 随机起点 + 边缘 pad 到 win_latent。
条件 dropout 在 collate/训练循环里做（cfg.p_flat_drop / p_f0_null）。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

PACK_CH = 31


class PitchDiTDataset(Dataset):
    def __init__(self, root: str, ids_file: str, win_latent: int = 600,
                 val: bool = False, val_fraction: float = 0.01, seed: int = 2026):
        self.root = Path(root)
        self.win = win_latent
        with open(ids_file) as f:
            ids = [l.strip() for l in f if l.strip()]
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(ids))
        n_val = max(1, int(len(ids) * val_fraction))
        self.ids = [ids[i] for i in sorted(idx[:n_val])] if val \
            else [ids[i] for i in sorted(idx[n_val:])]
        self.val = val
        self.rng = np.random.default_rng(seed + (1 if val else 0))

    def __len__(self):
        return len(self.ids)

    def _load(self, sid: str) -> dict:
        p = self.root / sid / "pair.npz"
        with np.load(p) as z:
            d = {k: z[k] for k in z.files}
        return d

    def __getitem__(self, i: int):
        sid = self.ids[i]
        d = self._load(sid)
        ori = d["ori_latent"]          # (T,64)
        flat = d["flat_latent"]
        pack = d["f0_pack"]            # (T,31)
        mask = d["chunk_mask"]         # (T,)
        T = min(len(ori), len(flat), len(pack), len(mask))
        ori, flat, pack, mask = ori[:T], flat[:T], pack[:T], mask[:T]

        if T > self.win:
            lo = T - self.win
            start = int(self.rng.integers(0, lo + 1)) if not self.val else 0
            ori = ori[start:start + self.win]
            flat = flat[start:start + self.win]
            pack = pack[start:start + self.win]
            mask = mask[start:start + self.win]
            T = self.win

        def pad_to(x, c):
            if x.ndim == 1:
                return np.pad(x, (0, self.win - len(x)), mode="edge")
            return np.pad(x, ((0, self.win - len(x)), (0, 0)), mode="edge")

        if T < self.win:
            ori, flat, pack = pad_to(ori, 64), pad_to(flat, 64), pad_to(pack, PACK_CH)
            mask = pad_to(mask, 1)

        return {
            "sid": sid,
            "ori_latent": torch.from_numpy(ori.astype(np.float32)),
            "flat_latent": torch.from_numpy(flat.astype(np.float32)),
            "f0_pack": torch.from_numpy(pack.astype(np.float32)),
            "chunk_mask": torch.from_numpy(mask.astype(np.float32)),
        }


def collate(batch):
    out = {}
    for k in ["ori_latent", "flat_latent", "f0_pack", "chunk_mask"]:
        out[k] = torch.stack([b[k] for b in batch])
    out["sid"] = [b["sid"] for b in batch]
    return out


def apply_cond_dropout(flat_latent: torch.Tensor, f0_pack: torch.Tensor,
                       p_flat_drop: float = 0.0, p_f0_null: float = 0.0
                       ) -> tuple[torch.Tensor, torch.Tensor]:
    """训练期条件 dropout（按样本整窗置空）。

    null 条件: flat 全零 latent + f0_pack 全零（让模型在 null 下学
    "无条件歌声先验"）。返回 (flat_dropped, pack_dropped)。
    """
    B = flat_latent.shape[0]
    drop_full = (torch.rand(B, device=flat_latent.device) < p_flat_drop)
    drop_f0 = (torch.rand(B, device=flat_latent.device) < p_f0_null)
    flat = torch.where(drop_full[:, None, None],
                       torch.zeros_like(flat_latent), flat_latent)
    pack = torch.where((drop_full | drop_f0)[:, None, None],
                       torch.zeros_like(f0_pack), f0_pack)
    return flat, pack
