#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""能不能把 ppg/f0 的不确定性关掉?

逐个开关试, 每档连提取两次比 max|Δ|:
  1. 现状(GPU 默认)
  2. torch.use_deterministic_algorithms(True) + cudnn 确定性
  3. CUBLAS_WORKSPACE_CONFIG=:4096:8 (须在进程启动前设, 由外层 env 给)
  4. 强制 CPU 提取(参考真值)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path("/data/nfs/xiaoyu/audio_edit")
sys.path.insert(0, str(ROOT / "audio_align_ace_rvq"))
sys.path.insert(0, str(ROOT / "audio_align_ace"))

import numpy as np
import torch

os.environ.setdefault("OMP_NUM_THREADS", "8")
import test_align_common as common
common.add_paths()
sys.path.insert(0, str(ROOT / "audio_align_ace_rvq"))
from samoye_feats import SamoyeExtractor


def dl(wav, ext):
    a = ext.ppg(wav)
    f0, pd = ext.f0(wav)
    return a, f0


def cmp(tag, x1, x2):
    d = np.abs(np.asarray(x1, np.float64) - np.asarray(x2, np.float64))
    print(f"  {tag:26s} max|Δ|={d.max():10.4f} mean|Δ|={d.mean():9.5f} "
          f"{'逐位一致' if d.max() == 0 else '不一致'}")


def main():
    wav = None
    import subprocess
    import soundfile as sf
    tmp = "/tmp/_diag_in.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i",
                    str(ROOT / "test_audio/197644.orig.m4a"), "-vn", "-ac", "1",
                    "-ar", "16000", "-c:a", "pcm_s16le", tmp], check=True)
    wav, _ = sf.read(tmp, dtype="float32")
    os.unlink(tmp)
    wav = wav[: 20 * 16000]
    print(f"输入 {len(wav)/16000:.1f}s  CUBLAS_WORKSPACE_CONFIG="
          f"{os.environ.get('CUBLAS_WORKSPACE_CONFIG', '(未设)')}")

    print("\n=== 1. GPU 默认 ===")
    ext = SamoyeExtractor(ROOT / "samoye", device="cuda:0", need=("ppg", "vec", "f0"))
    a1, f1 = dl(wav, ext)
    a2, f2 = dl(wav, ext)
    cmp("ppg", a1, a2)
    cmp("f0", f1, f2)

    print("\n=== 2. deterministic + cudnn 关 benchmark ===")
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    try:
        a3, f3 = dl(wav, ext)
        a4, f4 = dl(wav, ext)
        cmp("ppg", a3, a4)
        cmp("f0", f3, f4)
        cmp("ppg(默认 vs 确定)", a1, a3)
        cmp("f0 (默认 vs 确定)", f1, f3)
    except Exception as e:
        print(f"  失败: {e}")

    print("\n=== 3. CPU 提取(真值参考) ===")
    torch.use_deterministic_algorithms(False, warn_only=True)
    del ext
    torch.cuda.empty_cache()
    extc = SamoyeExtractor(ROOT / "samoye", device="cpu", need=("ppg", "vec", "f0"))
    b1, g1 = dl(wav, extc)
    b2, g2 = dl(wav, extc)
    cmp("ppg(CPU 两次)", b1, b2)
    cmp("f0 (CPU 两次)", g1, g2)
    cmp("ppg(GPU vs CPU)", a1, b1)
    cmp("f0 (GPU vs CPU)", f1, g1)


if __name__ == "__main__":
    main()
