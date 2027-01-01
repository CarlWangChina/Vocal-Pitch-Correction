#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""帧率定义与网格对齐工具。

各路特征的原生帧率(全部由下面这些常量单点定义, 不要在别处硬编码):

    hubert / whisper (ppg)   50 Hz   samoye 侧 hop=320 @16kHz
    f0 / periodicity        100 Hz   crepe hop=320 @16kHz(50Hz) 再 repeat 2
    Mimi RVQ                12.5 Hz  hop=1920 @24kHz

比例关系是整数: 50 / 12.5 = 4, 100 / 12.5 = 8。

对齐原则(见 todolist 第 3 条): **RVQ 帧数是基准, 永远不动**。samoye 侧特征
多了就截、少了就边缘复制, 统一贴到 codec 网格上。原因是 RVQ 码是模型的输出目标,
一旦重采样就不再是合法的码序列; 而 hubert/whisper/f0 是连续特征, 重采样只损失
一点精度。
"""

import numpy as np

# --------------------------------------------------------------------------- #
# 帧率常量
# --------------------------------------------------------------------------- #
FEAT_RATE = 50.0    # hubert / whisper
F0_RATE = 100.0     # f0 / periodicity
CODEC_RATE = 12.5   # Mimi RVQ

SR16 = 16000        # samoye 侧统一采样率
SR24 = 24000        # Mimi 采样率


def ratio(src_rate, dst_rate=CODEC_RATE):
    """src_rate 相对 dst_rate 的整数倍率, 不整除直接报错(帧率一旦改动要显式处理)。"""
    r = src_rate / dst_rate
    if abs(r - round(r)) > 1e-9:
        raise ValueError(f"帧率 {src_rate} 不是 {dst_rate} 的整数倍(比值 {r})")
    return int(round(r))


# --------------------------------------------------------------------------- #
# 网格对齐
# --------------------------------------------------------------------------- #
def _pad_or_trim(x, n):
    """把第 0 维调整到 n: 多了截断, 少了用最后一帧(空数组则用 0)复制补齐。"""
    t = x.shape[0]
    if t == n:
        return x
    if t > n:
        return x[:n]
    if t == 0:
        return np.zeros((n,) + x.shape[1:], dtype=x.dtype)
    pad = np.repeat(x[-1:], n - t, axis=0)
    return np.concatenate([x, pad], axis=0)


def fit_to_codec_grid(x, src_rate, n_codes, mode="mean", codec_rate=CODEC_RATE):
    """把原生帧率的特征贴到 codec 帧网格上。

    参数:
        x         (T,) 或 (T, D) 的特征, 第 0 维是时间
        src_rate  x 的原生帧率(FEAT_RATE 或 F0_RATE)
        n_codes   codec 帧数(基准, 输出的第 0 维)
        mode      "mean"  窗口内取均值      -> (n_codes,) / (n_codes, D)
                  "stack" 窗口内 r 帧拼通道 -> (n_codes, r) / (n_codes, r*D), 无损
                  "first" 取窗口第一帧      -> (n_codes,) / (n_codes, D)

    "stack" 是无损的(只是把时间轴折进通道轴), 训练时想保留 20ms/10ms 级别的
    时间细节就用它; "mean" 体积小 r 倍, 适合先跑通链路。
    """
    r = ratio(src_rate, codec_rate)
    x = np.asarray(x)
    squeeze = x.ndim == 1
    if squeeze:
        x = x[:, None]

    x = _pad_or_trim(x, n_codes * r)
    t, d = x.shape
    x = x.reshape(n_codes, r, d)

    if mode == "mean":
        out = x.mean(axis=1)
    elif mode == "first":
        out = x[:, 0, :]
    elif mode == "stack":
        out = x.reshape(n_codes, r * d)
    else:
        raise ValueError(f"未知 mode: {mode}")

    if squeeze and mode != "stack":
        out = out[:, 0]
    return out


def expected_codes(n_samples_24k, hop=1920):
    """给定 24kHz 采样点数, Mimi 应输出的帧数。"""
    return int(np.ceil(n_samples_24k / hop))


def rate_report(n_ppg, n_vec, n_f0, n_codes):
    """把各路帧数换算成秒, 便于发现某一路提取异常(返回可直接打日志的字符串)。"""
    return (
        f"ppg={n_ppg}({n_ppg / FEAT_RATE:.2f}s) "
        f"vec={n_vec}({n_vec / FEAT_RATE:.2f}s) "
        f"f0={n_f0}({n_f0 / F0_RATE:.2f}s) "
        f"codes={n_codes}({n_codes / CODEC_RATE:.2f}s)"
    )
