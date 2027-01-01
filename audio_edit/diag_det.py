#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""能否强制 crepe/whisper 确定? 四档对照, 每档同输入跑两次。

A. GPU 默认
B. GPU + cudnn.deterministic=True + benchmark=False
C. GPU + use_deterministic_algorithms(True, warn_only=False) —— 若报错即点名算子
D. CPU + 单线程(OMP=1)
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path("/data/nfs/xiaoyu/audio_edit")
sys.path.insert(0, str(ROOT / "audio_align_ace_rvq"))
sys.path.insert(0, str(ROOT / "audio_align_ace"))

import numpy as np
import torch

import test_align_common as common
common.add_paths()
sys.path.insert(0, str(ROOT / "audio_align_ace_rvq"))


def load_wav():
    tmp = "/tmp/_det.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i",
                    str(ROOT / "test_audio/197644.orig.m4a"), "-vn", "-ac", "1",
                    "-ar", "16000", "-c:a", "pcm_s16le", tmp], check=True)
    import soundfile as sf
    w, _ = sf.read(tmp, dtype="float32")
    return w[: 8 * 16000]


def trial(tag, device, w):
    from samoye_feats import SamoyeExtractor
    print(f"\n=== {tag} ===")
    try:
        ext = SamoyeExtractor(ROOT / "samoye", device=device,
                              need=("ppg", "vec", "f0"))
    except Exception as e:
        print(f"  加载失败: {e}")
        return
    try:
        f1, _ = ext.f0(w)
        f2, _ = ext.f0(w)
        p1, p2 = ext.ppg(w), ext.ppg(w)
        for nm, a, b in (("f0", f1, f2), ("ppg", p1, p2)):
            d = np.abs(a - b)
            print(f"  {nm:4s} max|Δ|={d.max():10.4f}  { '一致' if d.max()==0 else '不一致'}")
    except Exception as e:
        print(f"  推理报错: {type(e).__name__}: {e}")
    finally:
        del ext
        torch.cuda.empty_cache()


def main():
    w = load_wav()
    print(f"输入 {len(w)/16000:.1f}s  torch={torch.__version__}")

    trial("A. GPU 默认", "cuda:0", w)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    trial("B. GPU + cudnn.deterministic", "cuda:0", w)

    try:
        torch.use_deterministic_algorithms(True, warn_only=False)
        trial("C. GPU + 严格确定性(warn_only=False)", "cuda:0", w)
        torch.use_deterministic_algorithms(False)
    except Exception as e:
        print(f"\n=== C. ===\n  开关本身失败: {e}")
        torch.use_deterministic_algorithms(False)

    torch.set_num_threads(1)
    trial("D. CPU + 单线程", "cpu", w)


if __name__ == "__main__":
    main()
