#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""audio_align_ace 数据加载: 特征贴到 25Hz 模型网格, VAE FSQ 码做训练目标。

原生帧率: ppg/vec 50Hz, f0/pd 100Hz, ori fsq_codes 25Hz(VAE latent)。
模型网格 = 25Hz(FSQ 码帧数是基准, 永远不重采样): ppg/vec 池 2, f0/pd 池 4。f0 取 log1p。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

MODEL_RATE = 25.0
FEAT_RATE = 50.0
F0_RATE = 100.0

R_FEAT = int(FEAT_RATE / MODEL_RATE)   # 2
R_F0 = int(F0_RATE / MODEL_RATE)       # 4

PPG_DIM = 1280
VEC_DIM = 256
FEAT_DIM = PPG_DIM + VEC_DIM + 2


def _pool(x: np.ndarray, r: int, n: int) -> np.ndarray:
    """把 (T', ...) 池化 r 倍到 n 帧: 多裁少补, 再 (n, r, ...) 均值。"""
    x = np.asarray(x)
    target = n * r
    if x.shape[0] > target:
        x = x[:target]
    elif x.shape[0] < target:
        pad = np.repeat(x[-1:], target - x.shape[0], axis=0) if x.shape[0] else np.zeros(
            (target,) + x.shape[1:], dtype=x.dtype)
        x = np.concatenate([x, pad], axis=0)
    return x.reshape(n, r, *x.shape[1:]).mean(axis=1)


def build_feature(x: dict, n: int) -> np.ndarray:
    """把一个数据集 npz 的内容贴到 25Hz 网格, 拼成 (n, FEAT_DIM) float32。
    通道顺序 [ppg, vec, f0, pd]。f0 取 log1p。"""
    ppg = _pool(x["ppg"].astype(np.float32), R_FEAT, n)
    vec = _pool(x["vec"].astype(np.float32), R_FEAT, n)
    f0 = _pool(x["f0"].astype(np.float32), R_F0, n)
    pd = _pool(x["pd"].astype(np.float32), R_F0, n)
    f0 = np.log1p(f0)
    feat = np.concatenate([ppg, vec, f0[:, None], pd[:, None]], axis=1)
    return feat.astype(np.float32)


def load_npz(cache_dir: Path, dataset: str, sid: str) -> dict:
    with np.load(cache_dir / dataset / f"{sid}.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files if k != "meta"}


class FsqAlignDataset(Dataset):
    """一次返回一个 25Hz 窗的三元组: feat_ts/feat_ot + fsq_codes 目标。"""

    def __init__(self, ids, cache_dir, chunk_frames, is_train=True, seed=0):
        self.ids = list(ids)
        self.cache_dir = Path(cache_dir)
        self.chunk_frames = chunk_frames      # 30s * 25Hz = 750
        self.is_train = is_train
        self.seed = seed

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        sid = self.ids[idx]
        ts = load_npz(self.cache_dir, "timeshift", sid)
        ot = load_npz(self.cache_dir, "outtune", sid)
        ori = load_npz(self.cache_dir, "ori", sid)

        if "fsq_codes" not in ori:
            raise RuntimeError(f"ori 缓存缺少 fsq_codes({sid}), 需先跑 encode_fsq_codes")

        # 帧数基准 = fsq_codes 长度(25Hz, 不重采样)
        T = len(ori["fsq_codes"])

        feat_ts = build_feature(ts, T)
        feat_ot = build_feature(ot, T)
        fsq_codes = np.asarray(ori["fsq_codes"], dtype=np.int64)[:T]   # (T, D) @25Hz

        C = self.chunk_frames
        if T >= C:
            if self.is_train:
                start = torch.randint(0, T - C + 1, (1,)).item()
            else:
                start = (self.seed + idx) % (T - C + 1)
            sl = slice(start, start + C)
            mask = np.zeros(C, dtype=bool)
        else:
            sl = slice(0, T)
            mask = np.zeros(C, dtype=bool)
            mask[T:] = True

        def _pad(a):
            out = np.zeros((C,) + a.shape[1:], dtype=a.dtype)
            out[: a.shape[0]] = a
            return out

        return {
            "feat_ts": torch.from_numpy(_pad(feat_ts[sl])),
            "feat_ot": torch.from_numpy(_pad(feat_ot[sl])),
            "fsq_codes_ori": torch.from_numpy(_pad(fsq_codes[sl])),
            "mask": torch.from_numpy(mask),
        }


def collate(batch):
    out = {}
    for k in batch[0]:
        out[k] = torch.stack([b[k] for b in batch], dim=0)
    return out


def load_ids(id_list_path: Path, val_fraction: float, seed: int):
    ids = [ln.strip() for ln in open(id_list_path, encoding="utf-8")
           if ln.strip() and not ln.startswith("#")]
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    n_val = max(1, int(len(ids) * val_fraction))
    return ids[n_val:], ids[:n_val]
