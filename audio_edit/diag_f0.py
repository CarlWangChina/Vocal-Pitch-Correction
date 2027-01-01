#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""f0 的不确定性是"只有首次调用不同"还是"每次都不同"?

连提取 4 次, 两两比较。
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

os.environ.setdefault("OMP_NUM_THREADS", "8")
import test_align_common as common
common.add_paths()
sys.path.insert(0, str(ROOT / "audio_align_ace_rvq"))
from samoye_feats import SamoyeExtractor


def main():
    tmp = "/tmp/_f0.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i",
                    str(ROOT / "test_audio/197644.orig.m4a"), "-vn", "-ac", "1",
                    "-ar", "16000", "-c:a", "pcm_s16le", tmp], check=True)
    import soundfile as sf
    w, _ = sf.read(tmp, dtype="float32")
    w = w[: 10 * 16000]
    ext = SamoyeExtractor(ROOT / "samoye", device="cuda:0", need=("ppg", "vec", "f0"))

    print("=== f0 连提取 4 次 ===")
    f0s = []
    for i in range(4):
        f, p = ext.f0(w)
        f0s.append(f)
        print(f"  run{i+1}: mean={f.mean():.4f} 等零帧={int((f == 0).sum())}")
    print()
    for i in range(1, 4):
        d = np.abs(f0s[0] - f0s[i])
        print(f"  run1 vs run{i+1}: max|Δ|={d.max():.4f} mean|Δ|={d.mean():.4f}")
    for i in range(2, 4):
        d = np.abs(f0s[1] - f0s[i])
        print(f"  run2 vs run{i+1}: max|Δ|={d.max():.4f} mean|Δ|={d.mean():.4f}")

    print("\n=== ppg 连提取 4 次 ===")
    ps = [ext.ppg(w) for _ in range(4)]
    for i in range(1, 4):
        d = np.abs(ps[0] - ps[i])
        print(f"  run1 vs run{i+1}: max|Δ|={d.max():.4f} mean|Δ|={d.mean():.4f}")
    for i in range(2, 4):
        d = np.abs(ps[1] - ps[i])
        print(f"  run2 vs run{i+1}: max|Δ|={d.max():.4f} mean|Δ|={d.mean():.4f}")

    # 直接测 crepe 裸调用, 绕开 SamoyeExtractor
    print("\n=== crepe 裸调用 3 次 ===")
    import crepe
    a = torch.tensor(np.copy(w))[None].float().cuda()
    outs = []
    for i in range(3):
        pit, _ = crepe.predict(a, 16000, 320, 50, 1000, "full", batch_size=512,
                               device="cuda:0", return_periodicity=True)
        outs.append(pit.detach().cpu().numpy())
        print(f"  crepe run{i+1}: mean={outs[-1].mean():.4f}")
    for i in range(1, 3):
        d = np.abs(outs[0] - outs[i])
        print(f"  crepe run1 vs run{i+1}: max|Δ|={d.max():.4f} mean|Δ|={d.mean():.4f}")


if __name__ == "__main__":
    main()
