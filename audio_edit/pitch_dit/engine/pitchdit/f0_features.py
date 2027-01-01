#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""f0(100Hz) → 25Hz f0_pack(31ch) 特征构造。

f0_pack 每帧 31 通道（与 ctx 的 96 通道布局中 f0 段一致）:
  [0]  log2(f0/ref) 归一（voiced 帧; unvoiced=0）
  [1]  voiced 指示 (0/1)
  [2]  pyin/crepe 置信度
  [3]  局部斜率 (logf0 一阶差分, 25Hz 域)
  [4]  二阶差分
  [5]  半音域 f0/110 的 tanh 压缩绝对值（提供绝对音高锚点）
  [6..29] 24 段 coarse 独热: 每 bin 2 半音, 55Hz(A1) 起 48 半音覆盖到 A5+（跨八度歧义消解）
  [30] 保留 1 通道（未来: vibrato/音符边界等），当前置零
约定: 输入 f0 数组为 100Hz 帧，置信度同长; 单位 Hz; unvoiced = 0 Hz。
"""
from __future__ import annotations

import numpy as np

F0_HZ = 100
LATENT_HZ = 25
PACK_CH = 31
COARSE_BINS = 24   # 每 bin 2 半音, 55Hz 起 48 半音覆盖 A1~A5+
REF_LOW = 55.0   # A1，男低下限
REF_HIGH = 880.0  # A5，女高上限


def f0_pack_from_f0(f0_100: np.ndarray, conf_100: np.ndarray) -> np.ndarray:
    """(T100,) f0 + conf → (T25, 31) pack。窗口=4 帧取中位。"""
    f0 = np.asarray(f0_100, dtype=np.float32)
    conf = np.asarray(conf_100, dtype=np.float32)
    T100 = len(f0)
    T25 = (T100 + 3) // 4

    def pool_median(x):
        pad = T25 * 4 - T100
        if pad > 0:
            x = np.pad(x, (0, pad), mode="edge")
        return np.median(x.reshape(T25, 4), axis=1)

    def pool_mean(x):
        pad = T25 * 4 - T100
        if pad > 0:
            x = np.pad(x, (0, pad), mode="edge")
        return x.reshape(T25, 4).mean(axis=1)

    voiced = (f0 > 0).astype(np.float32)
    f0_m = pool_median(f0)
    conf_m = pool_median(conf)
    voiced_m = pool_mean(voiced)

    logf0 = np.zeros_like(f0_m)
    nz = f0_m > 0
    logf0[nz] = np.log2(f0_m[nz])
    # 归一: log2(55)≈5.78 ~ log2(880)≈9.78 → [0,1]
    lf_norm = np.clip((logf0 - np.log2(REF_LOW)) /
                      (np.log2(REF_HIGH) - np.log2(REF_LOW)), 0.0, 1.0)
    lf_norm[~nz] = 0.0

    slope = np.zeros_like(logf0)
    slope[1:] = logf0[1:] - logf0[:-1]
    slope[~nz] = 0.0
    slope[1:][~nz[1:]] = 0.0
    slope2 = np.zeros_like(logf0)
    slope2[1:] = slope[1:] - slope[:-1]

    semitone_abs = np.tanh((logf0 - np.log2(110.0)) * 2.0)  # 以 A2=110Hz 为锚
    semitone_abs[~nz] = 0.0

    # coarse 软独热: 以半音为单位 16 bins，跨 1.33 oct（bin 宽 1 semitone，
    # 中心 = 0..15 半音相对 REF_LOW），超出范围的 voiced 帧落到最近 bin
    semis = np.zeros_like(logf0)
    semis[nz] = (logf0[nz] - np.log2(REF_LOW)) * 12.0
    coarse = np.clip(np.round(semis / 2.0), 0, COARSE_BINS - 1).astype(int)  # 2 半音/bin
    coarse_soft = np.zeros((T25, COARSE_BINS), dtype=np.float32)
    coarse_soft[np.arange(T25), coarse] = 1.0
    coarse_soft[~nz] = 0.0

    pack = np.zeros((T25, PACK_CH), dtype=np.float32)
    pack[:, 0] = lf_norm
    pack[:, 1] = voiced_m
    pack[:, 2] = conf_m
    pack[:, 3] = np.clip(slope * 8.0, -1, 1)
    pack[:, 4] = np.clip(slope2 * 8.0, -1, 1)
    pack[:, 5] = semitone_abs
    pack[:, 6:30] = coarse_soft
    return pack


def flat_f0_for_training(f0_100: np.ndarray, kind: str = "zero") -> np.ndarray:
    """训练用的"拍平"参考 f0 —— 传给 WORLD 拍平阶段（离线，见 scripts/make_flat_mel.py）。

    这里只定义拍平目标曲线: 训练对 (ori, flat) 共享同一 sp/ap 包络，
    f0 分别是真实旋律 vs 常数中位音高（全曲 voiced 帧中位数）。
    kind="zero" → WORLD 输入 f0×0（diffpitch 惯例）; "median" → 常数中位（更自然）。
    """
    f0 = np.asarray(f0_100, dtype=np.float32)
    nz = f0 > 0
    if nz.sum() == 0:
        return np.zeros_like(f0)
    med = float(np.median(f0[nz]))
    if kind == "zero":
        return np.zeros_like(f0)
    out = np.zeros_like(f0)
    out[nz] = med
    return out
