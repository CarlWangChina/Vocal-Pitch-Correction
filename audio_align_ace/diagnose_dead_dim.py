#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""逐维诊断: 预测 FSQ 码 vs ori 真实码, 找出死维/偏置维(低频 B 音嫌疑)。

只做 numpy 统计(不加载 VAE, CPU 秒级), 输出:
  - 每维 acc / 预测偏置 bias / 预测 std(≈0=死维) / 真实 std / 均值 / fsq_scale。
用法:
    python diagnose_dead_dim.py --step-dir <test_output/audio_align_ace/40000>
"""
from __future__ import annotations

import os
import argparse
from pathlib import Path

import numpy as np

TEST_IDS = ["181950", "188067", "197644", "200070", "201297", "202501", "203030", "203150"]
CACHE = Path(str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/data/cache")
SCALE = Path(str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/audio_align_ace/fsq_scale.npy")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--step-dir", required=True, help="含 {sid}_codes.npy 的测试输出目录")
    p.add_argument("--max-frames", type=int, default=750)
    args = p.parse_args()

    step = Path(args.step_dir)
    scale = np.load(SCALE).astype(np.float32)  # [64]

    acc_sum = np.zeros(64, dtype=np.float64)
    bias_sum = np.zeros(64, dtype=np.float64)
    pred_mean_sum = np.zeros(64, dtype=np.float64)
    pred_std_sum = np.zeros(64, dtype=np.float64)
    gt_mean_sum = np.zeros(64, dtype=np.float64)
    gt_std_sum = np.zeros(64, dtype=np.float64)
    n = 0
    for sid in TEST_IDS:
        codes_file = step / f"{sid}_codes.npy"
        if not codes_file.exists():
            print(f"[skip] {sid}: 无 {codes_file.name}")
            continue
        pred = np.load(codes_file)[: args.max_frames]            # [T,64] uint8
        with np.load(CACHE / "ori" / f"{sid}.npz", allow_pickle=False) as z:
            gt = z["fsq_codes"][: args.max_frames]                # [T,64]
        T = min(pred.shape[0], gt.shape[0])
        pred, gt = pred[:T], gt[:T]
        acc = (pred == gt).mean(axis=0).astype(np.float64)
        bias = (pred.astype(np.int32) - gt.astype(np.int32)).mean(axis=0).astype(np.float64)
        acc_sum += acc
        bias_sum += bias
        pred_mean_sum += pred.mean(axis=0)
        pred_std_sum += pred.std(axis=0)
        gt_mean_sum += gt.mean(axis=0)
        gt_std_sum += gt.std(axis=0)
        n += 1

    if n == 0:
        raise SystemExit(f"{step} 下无测试码文件")

    acc = acc_sum / n
    bias = bias_sum / n
    pred_mean = pred_mean_sum / n
    pred_std = pred_std_sum / n
    gt_mean = gt_mean_sum / n
    gt_std = gt_std_sum / n

    order = np.argsort(acc)  # 最差在前
    print(f"测试 {n} 首, 帧数 {args.max_frames} | 整体 acc={acc.mean():.4f}")
    print(f"{'dim':>3} {'acc':>6} {'bias':>6} {'pred_std':>8} {'gt_std':>7} {'pred_mean':>9} {'gt_mean':>8} {'scale':>7}  标志")
    for d in order:
        flag = ""
        if pred_std[d] < 0.5:
            flag += "DEAD "
        if abs(bias[d]) > 1.0:
            flag += "BIAS "
        print(f"{d:>3} {acc[d]:6.3f} {bias[d]:6.2f} {pred_std[d]:8.2f} {gt_std[d]:7.2f} "
              f"{pred_mean[d]:9.2f} {gt_mean[d]:8.2f} {scale[d]:7.2f}  {flag}")

    print("---")
    print(f"最差 8 维(按 acc): {order[:8].tolist()}")
    dead = [d for d in range(64) if pred_std[d] < 0.5]
    biased = [d for d in range(64) if abs(bias[d]) > 1.0]
    print(f"死维(pred_std<0.5): {dead}")
    print(f"偏置维(|bias|>1.0): {biased}")
    print("低频嫌疑(死 or 偏置, 附 scale):")
    for d in sorted(set(dead) | set(biased)):
        print(f"  dim {d:>2}: acc={acc[d]:.3f} bias={bias[d]:+.2f} pred_std={pred_std[d]:.2f} "
              f"gt_std={gt_std[d]:.2f} scale={scale[d]:.2f}")


if __name__ == "__main__":
    main()
