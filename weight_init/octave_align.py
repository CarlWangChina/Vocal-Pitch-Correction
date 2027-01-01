#!/usr/bin/env python3
"""八度对齐: 在 softdtw 精修之后调用。

ts_map[t]=j 已把用户 25Hz 帧 t 与参考 25Hz 帧 j 在时间上对齐, 据此逐帧配对
(f0_user[4t+u], f0_ref[4j+u]); 双方都 voiced(f0>0) 才计入 —— 静音与门控
剔除(amap=-1)的位置不计入。对整八度候选 k∈[-max_k, max_k] 计算
L1(k) = Σ |log2(f_user) - log2(f_ref) - k|, 取 L1 最小的 k。
输出 f0 用参考 f0 × 2^k (default/tempo 两种模式同样适用)。
"""
from __future__ import annotations

import numpy as np

SUB = 4  # 25Hz 网格 -> 100Hz f0


def octave_shift_l1(f0_user, f0_ref, amap25, max_k=2, min_pairs=50):
    """返回 (k, stats)。k=0 表示不动; stats 里带诊断信息。"""
    fu = np.asarray(f0_user, dtype=np.float64)
    fr = np.asarray(f0_ref, dtype=np.float64)
    amap = np.asarray(amap25).astype(np.int64)
    T = min(len(amap), len(fu) // SUB)
    diffs = []
    for t in range(T):
        j = int(amap[t])
        if j < 0:                       # 门控剔除
            continue
        i0, j0 = SUB * t, SUB * j
        if j0 + SUB > len(fr) or i0 + SUB > len(fu):
            continue
        a = fu[i0:i0 + SUB]
        b = fr[j0:j0 + SUB]
        m = (a > 0) & (b > 0)           # 静音不计入
        if m.any():
            diffs.append(np.log2(a[m]) - np.log2(b[m]))
    if not diffs:
        return 0, {"octave_applied": False, "k": 0,
                   "reason": "no voiced pairs", "voiced_pairs": 0}
    d = np.concatenate(diffs)
    if len(d) < min_pairs:
        return 0, {"octave_applied": False, "k": 0,
                   "reason": f"voiced_pairs={len(d)}<{min_pairs}",
                   "voiced_pairs": int(len(d))}
    ks = np.arange(-max_k, max_k + 1)
    l1 = np.array([np.abs(d - k).mean() for k in ks])
    k = int(ks[int(np.argmin(l1))])
    stats = {
        "voiced_pairs": int(len(d)),
        "median_oct": round(float(np.median(d)), 4),
        "l1_mean_at_0": round(float(l1[ks == 0][0]), 4),
        "l1_mean_best": round(float(l1.min()), 4),
        "k": k, "shift_st": 12 * k,
        "octave_applied": k != 0,
        "at_boundary": abs(k) >= max_k,
    }
    return k, stats


def scale_f0(f0_out, k):
    """参考 f0 整体乘 2^k; f0<=0(静音)保持 0。"""
    if k == 0:
        return f0_out
    out = np.asarray(f0_out, dtype=np.float32) * (2.0 ** k)
    return np.where(np.asarray(f0_out) > 0, out, 0.0).astype(np.float32)
