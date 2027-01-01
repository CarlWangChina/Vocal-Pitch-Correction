#!/usr/bin/env python3
"""节奏修正(时间轴对调)辅助模块。

约定: ts_map[t] = j 表示用户 25Hz 帧 t 对应参考 25Hz 帧 j(-1 = 门控剔除)。

默认模式: 输出时间轴 = 用户时间轴, 把参考 f0 顺映射过来覆盖用户 f0。
节奏修正模式: 反过来 —— 输出时间轴 = 参考时间轴, 把**用户**的
whisper/hubert 帧特征逆映射到参考时间轴, f0 直接用参考 f0。
"""
from __future__ import annotations

import numpy as np

FPS25 = 25.0


def build_inverse_map(amap, n_user25, n_ref25, gap_frames=25):
    """由 ts_map 求逆映射。

    inv[j]  = 参考 25Hz 帧 j 对应的用户 25Hz 帧(浮点, 可为小数 -> 特征插值)
    env25[j]= 1 表示该参考帧附近 gap_frames 帧内有用户内容可用, 0 表示
              用户那边完全没有覆盖(门控剔除/录音比参考短太多), 应静音
    lo, hi  = 实际被用户内容覆盖的参考帧范围
    """
    T = int(min(len(amap), n_user25))
    if T <= 0:
        raise ValueError("ts_map 为空")
    j = np.asarray(amap[:T]).astype(np.int64)
    valid = j >= 0
    if not valid.any():
        raise ValueError("ts_map 全为 -1(门控剔除了全部帧), 无法做节奏修正")
    jj = np.clip(j[valid], 0, n_ref25 - 1)
    tt = np.arange(T, dtype=np.float64)[valid]
    cnt = np.bincount(jj, minlength=n_ref25)
    ssum = np.bincount(jj, weights=tt, minlength=n_ref25)
    hit = cnt > 0
    xj = np.nonzero(hit)[0]
    centers = ssum[xj] / cnt[xj]     # 同一参考帧被多个用户帧命中 -> 取中心
    inv = np.interp(np.arange(n_ref25, dtype=np.float64), xj, centers)
    inv = np.clip(inv, 0.0, T - 1.0).astype(np.float32)
    near = np.convolve(hit.astype(np.float32),
                       np.ones(2 * gap_frames + 1, np.float32),
                       mode="same") > 0
    env = near.astype(np.float32)
    return inv, env, int(xj[0]), int(xj[-1])


def warp_features(feat, inv, fps_ratio=4, chunk=4096):
    """把用户 100Hz 帧特征 [N, D] 按 inv(25Hz) 线性插值到参考时间轴, 返回 [M, D]。

    fps_ratio=4: 25Hz 网格 -> 100Hz 合成网格。
    """
    feat = np.ascontiguousarray(feat, dtype=np.float32)
    n_in = feat.shape[0]
    n_out = int(len(inv) * fps_ratio)
    out = np.empty((n_out, feat.shape[1]), dtype=np.float32)
    for s in range(0, n_out, chunk):
        e = min(n_out, s + chunk)
        n = np.arange(s, e, dtype=np.int64)
        p = inv[n // fps_ratio].astype(np.float64) * fps_ratio + (n % fps_ratio)
        p = np.clip(p, 0.0, n_in - 1.0)
        a = np.floor(p).astype(np.int64)
        b = np.minimum(a + 1, n_in - 1)
        w = (p - a).astype(np.float32)[:, None]
        out[s:e] = feat[a] * (1.0 - w) + feat[b] * w
    return out


def warp_frame_tensor(t, inv, fps_ratio=4):
    """(1, D, N) 逐帧张量按 inv 搬到参考时间轴 -> (1, D, M)。最近邻取样。"""
    n_out = int(len(inv) * fps_ratio)
    n = np.arange(n_out, dtype=np.int64)
    p = inv[n // fps_ratio].astype(np.float64) * fps_ratio + (n % fps_ratio)
    idx = np.clip(np.round(p), 0, t.shape[-1] - 1).astype(np.int64)
    return t[:, :, idx]
