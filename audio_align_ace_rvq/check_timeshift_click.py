#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用 click track 给 timeshift 打真值: 节奏到底被移动了多少(音频侧直接量)。

背景: 用包络互相关从音乐里估"局部时移"不可信 —— 对照实验里"只改音高不改时间"的
outtune 也报出 384/702ms 的假偏移, 和真实 timeshift 的 406/960ms 一样大(度量被变调
破坏/锁到错误极值)。所以改用已知脉冲串:

  1) 合成 click track(48k, 每 0.5s 一个 10ms 短促 click), 30s
  2) 调**同一个** common.gen_timeshift(训练用的 process_one + 同 cfg)生成失真
  3) 在输入/输出里检测 click 位置(5ms 包络峰值)
  4) 与 timemap 解析预测的输出位置对照(检验 rubberband 是否真按 map 搬)

输出: 每 click 位移(去整体平移) rms/最大 ms + 解析预测误差。
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "audio_align_ace"))
import test_align_common as common  # noqa: E402

common.add_paths()
import soundfile as sf  # noqa: E402
from audio_make_timeshift import gen_segment_bounds, gen_timemap  # noqa: E402

SR48 = common.SR48
SR16 = common.SR16


def make_click_track(path, dur=30.0, period=0.5, sr=SR48, rng=None):
    """click 串。rng 给定则用随机间距 U[0.15,0.45)s(匹配无歧义, 不会被整周期错配)。"""
    n = int(dur * sr)
    x = np.zeros(n, dtype=np.float32)
    if rng is None:
        pos = np.arange(int(0.2 * sr), n - int(0.05 * sr), int(period * sr))
    else:
        pos, p = [], int(0.2 * sr)
        while p < n - int(0.05 * sr):
            pos.append(p)
            p += int(rng.uniform(0.15, 0.45) * sr)
    t = np.arange(int(0.010 * sr)) / sr
    click = (np.sin(2 * np.pi * 1000 * t) * np.exp(-t / 0.002)).astype(np.float32)
    for p in pos:
        x[p : p + click.size] += click
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), x, sr)
    if rng is not None:
        print(f"  click 数 {len(pos)}, 间距中值 {np.median(np.diff(pos)) / sr * 1000:.0f}ms (随机)")
    else:
        print(f"  click 数 {len(pos)}, 等距 {period}s")
    return np.asarray(pos, dtype=np.float64) / sr, x


def detect_clicks(wav16, hop_s=0.005, thr_frac=0.25):
    """包络(5ms, 取 abs 峰值)峰值检测; 返回 click 时间(秒)与包络。"""
    h = int(round(hop_s * SR16))
    n = len(wav16) // h
    e = np.abs(np.asarray(wav16)[: n * h].reshape(n, h)).max(axis=1)
    thr = thr_frac * e.max()
    ts, i = [], 1
    while i < n - 1:
        if e[i] > thr and e[i] >= e[i - 1] and e[i] > e[i + 1]:
            # 峰内取极大
            j = i
            while j + 1 < n and e[j + 1] >= e[j] and e[j + 1] > thr:
                j += 1
            ts.append((j * h + int(np.argmax(np.abs(np.asarray(wav16)[j * h : (j + 1) * h])))) / SR16)
            i = j + 6                      # 跳过 click 尾部
        else:
            i += 1
    return np.asarray(ts), e


def analytic_targets(bounds, target, src_times):
    sp = np.asarray(bounds, dtype=np.float64) / SR48
    tp = np.asarray(target, dtype=np.float64) / SR48
    return np.interp(src_times, sp, tp)


def match_monotone(src, det, max_skip_pen=0.30):
    """把检测到的输出 click 单调匹配到源 click(允许任一侧跳过), 返回 [(i_src, i_det)]。

    DP: 代价 = 匹配代价(秒) + 跳过惩罚; 用邻近约束防乱配。
    """
    ns, nd = len(src), len(det)
    BIG = 1e9
    dp = np.full((ns + 1, nd + 1), BIG)
    bk = np.zeros((ns + 1, nd + 1), dtype=np.int8)     # 0:匹配 1:跳src 2:跳det
    dp[0, 0] = 0.0
    for i in range(ns + 1):
        for j in range(nd + 1):
            if dp[i, j] >= BIG:
                continue
            if i < ns and j < nd:
                c = dp[i, j] + abs(src[i] - det[j])
                if c < dp[i + 1, j + 1]:
                    dp[i + 1, j + 1], bk[i + 1, j + 1] = c, 0
            if i < ns:
                c = dp[i, j] + max_skip_pen
                if c < dp[i + 1, j]:
                    dp[i + 1, j], bk[i + 1, j] = c, 1
            if j < nd:
                c = dp[i, j] + max_skip_pen
                if c < dp[i, j + 1]:
                    dp[i, j + 1], bk[i, j + 1] = c, 2
    pairs, i, j = [], ns, nd
    while i or j:
        k = bk[i, j]
        if k == 0:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif k == 1:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="/tmp/click_truth")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dur", type=float, default=30.0)
    p.add_argument("--period", type=float, default=0.5)
    p.add_argument("--gpu", type=int, default=None)
    args = p.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cin = out / "click_in.wav"
    cout = out / "click_ts.m4a"
    src_t, x = make_click_track(cin, args.dur, args.period, rng=random.Random(args.seed - 1))
    print(f"输入 click track: {cin}  {len(x) / SR48:.1f}s")

    common.gen_timeshift(cin, cout, seed=args.seed)
    print(f"timeshift(同一 process_one, cfg={common.TIMESHIFT_CFG}) -> {cout}")

    # 复算 timemap(与 process_one 同 rng 顺序)
    rng = random.Random(args.seed)
    cfg = common.TIMESHIFT_CFG
    gs = cfg.get("max_global_shift", 0.0)
    n48 = x.shape[0]
    glob = int(round(rng.uniform(-gs, gs) * SR48)) if gs > 0 else 0
    b = gen_segment_bounds(n48, SR48, cfg["min_seg_s"], rng)
    txt, n_seg = gen_timemap(b, n48, SR48, cfg["max_shift"], rng)
    tgt = {}
    for ln in txt.strip().split("\n"):
        a, t = ln.split()
        tgt[int(a)] = int(t)
    target = [tgt[bb] for bb in b]
    pred_t = analytic_targets(b, target, src_t)
    ds = [abs(target[j] - b[j]) / SR48 * 1000 for j in range(1, len(b) - 1) if j % 2 == 1]
    print(f"  段数 {n_seg}, 移动的连接点 {len(ds)} 个, |d| 中值 {np.median(ds):.0f}ms / "
          f"最大 {np.max(ds):.0f}ms, 整体平移 {glob / SR48 * 1000:+.0f}ms")

    t_in, _ = detect_clicks(common.decode16(cin))
    t_out, _ = detect_clicks(common.decode16(cout))
    print(f"\n检测到 click: 输入 {len(t_in)} 个, 输出 {len(t_out)} 个")
    pairs = match_monotone(t_in, t_out)
    src = np.asarray([t_in[i] for i, _ in pairs])
    meas = np.asarray([t_out[j] for _, j in pairs])
    print(f"  单调匹配成功 {len(pairs)} 对")

    bs = np.asarray(b, dtype=np.float64) / SR48
    ts_ = np.asarray(target, dtype=np.float64) / SR48
    pv = np.interp(src, bs, ts_)                        # 假设 map = 源->输出
    pv_inv = np.interp(meas, ts_, bs)                   # 假设 map = 输出->源

    dev_meas = (meas - src) * 1000.0
    dev_fwd = (pv - src) * 1000.0
    dev_inv = (meas - pv_inv) * 1000.0
    base = np.median(dev_meas)
    print(f"\n  {'#':>3} {'源s':>7} {'实测s':>8} {'实测位移ms':>10} {'去平移':>8} "
          f"{'正解预测ms':>10} {'误差':>7} {'反解预测ms':>10}")
    for i in range(0, len(pairs), max(1, len(pairs) // 15)):
        print(f"  {i:>3} {src[i]:>7.2f} {meas[i]:>8.3f} {dev_meas[i]:>10.0f} "
              f"{dev_meas[i] - base:>8.0f} {dev_fwd[i]:>10.0f} "
              f"{dev_meas[i] - dev_fwd[i]:>7.0f} {dev_inv[i]:>10.0f}")

    def rep(tag, d):
        return (f"  {tag:<34} rms {np.sqrt(((d - np.median(d)) ** 2).mean()):>5.0f}ms / "
                f"最大 {np.abs(d - np.median(d)).max():>5.0f}ms")

    print(f"\n  click 位移(去掉整体平移 {base:+.0f}ms):")
    print(rep("实测(输出重定位 - 输入)", dev_meas))
    print(rep("正解 map 预测", dev_fwd))
    print(rep("反解 map 预测", dev_inv))
    e_fwd = dev_meas - dev_fwd
    e_inv = dev_meas - dev_inv
    print(f"\n  实测 vs 正解 误差: rms {np.sqrt((e_fwd ** 2).mean()):.0f}ms / 最大 {np.abs(e_fwd).max():.0f}ms")
    print(f"  实测 vs 反解 误差: rms {np.sqrt((e_inv ** 2).mean()):.0f}ms / 最大 {np.abs(e_inv).max():.0f}ms")
    print("  (哪个小就说明 rubberband 的 timemap 语义是哪个方向)")


if __name__ == "__main__":
    main()
