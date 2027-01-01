#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_spk_mel_basis.py — audio_edit env(有 librosa)专用。

1) 生成 spk mel 基矩阵(librosa.filters.mel, 与 samoye AudioProcessor 完全同参),
   存成 npy 供 acestep env 的 enhance_timbre.py 加载(那个 env 没有 librosa)。
2) **数值校验**: 用 samoye 自己的 AudioProcessor.melspectrogram 与 enhance_timbre.spk_mel
   在同一段真实音频上逐点对比, 打印最大绝对误差 —— 不通过就不能用这个 mel。

用法(audio_edit env):
    python make_spk_mel_basis.py [--out <npy>]
"""
from __future__ import annotations

import os
import argparse
import subprocess
import sys
from pathlib import Path

import librosa
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/samoye")

SPK_SR, SPK_MEL, SPK_N_FFT, SPK_HOP, SPK_WIN = 16000, 80, 1024, 256, 1024


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(HERE / "spk_mel_basis.npy"))
    p.add_argument("--audio", default=str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/data/audio_ori/181950.m4a")
    args = p.parse_args()

    basis = librosa.filters.mel(sr=SPK_SR, n_fft=SPK_N_FFT, n_mels=SPK_MEL,
                                fmin=0.0, fmax=8000.0).astype(np.float32)
    np.save(args.out, basis)
    print(f"mel 基矩阵已保存: {args.out}  shape={basis.shape} dtype={basis.dtype}")

    # ---- 数值校验: 参考实现(samoye) vs 我的 torch 复刻 ----
    from prepare.preprocess_speaker import SpkEncoderHelper
    from enhance_timbre import spk_mel

    h = SpkEncoderHelper()
    ap = h.speaker_encoder_ap
    print("参考 AudioProcessor 参数: sr=%s n_fft=%s hop=%s win=%s n_mels=%s preemph=%s "
          "top_db=%s ref_db=%s min_db=%s max_norm=%s spec_gain=%s base=%s"
          % (ap.sample_rate, ap.fft_size, ap.hop_length, ap.win_length, ap.num_mels,
             ap.preemphasis, ap.trim_db, ap.ref_level_db, ap.min_level_db,
             ap.max_norm, ap.spec_gain, ap.base))

    # 参考: 完整复刻 load_wav(librosa 读 16k 单声道 -> trim_silence -> sound_norm)
    #       再 melspectrogram。两边的 trim/norm 都由各自实现内部完成, 输入保持原始波形。
    y, _ = librosa.load(args.audio, sr=SPK_SR)
    try:
        yr = ap.trim_silence(y)
    except ValueError:
        print(" [!] 参考侧 trim 失败, 跳过 trim")
        yr = y
    yr = ap.sound_norm(yr)
    ref = ap.melspectrogram(yr)                     # (80, T_ref)

    # 我的实现: 同一原始波形(spk_mel 内部自己做 trim -> norm)
    mine_t = spk_mel(torch.from_numpy(y.astype(np.float32)), torch.from_numpy(basis))
    mine = mine_t.numpy().T

    print(f"参考 mel shape={ref.shape}  我的 mel shape={mine.shape}")
    if mine.shape != ref.shape:
        n = min(mine.shape[1], ref.shape[1])
        print(f"!! 长度不一致, 只比较前 {n} 帧(trim 帧对齐差异)")
        a, b = ref[:, :n], mine[:, :n]
    else:
        a, b = ref, mine
    d = np.abs(a - b)
    print(f"逐点最大绝对误差 = {d.max():.6f}   均值 = {d.mean():.6f}")
    print(f"参考取值范围 [{ref.min():.3f}, {ref.max():.3f}]")
    if d.max() < 1e-3:
        print("校验通过: torch 复刻与 samoye 参考实现一致(误差 < 1e-3)")
    else:
        print("!! 校验未通过, 需要逐项排查 mel 公式")


if __name__ == "__main__":
    main()
