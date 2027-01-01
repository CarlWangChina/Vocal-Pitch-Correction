#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""决定性实验: 随机源在 crepe 的哪一段?

1. 同一 frames 张量 -> model() 两次: logits 是否一致
2. 同一 wav -> preprocess() 两次: frames 是否一致
3. 同一 wav -> 全 predict 两次: pitch 是否一致
4. 强制 audio 先做 .clone()/contiguous 再 predict: 是否影响
5. whisper ppg: 关掉 randn 后是否一致(验证 ppg 随机性来源)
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
sys.path.insert(0, str(ROOT / "samoye"))


def cmp(tag, a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    d = np.abs(a - b)
    print(f"  {tag:28s} max|Δ|={d.max():12.6g} mean|Δ|={d.mean():10.4g} "
          f"{'逐位一致' if d.max() == 0 else '不一致'}")


def main():
    tmp = "/tmp/_crepe.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i",
                    str(ROOT / "test_audio/197644.orig.m4a"), "-vn", "-ac", "1",
                    "-ar", "16000", "-c:a", "pcm_s16le", tmp], check=True)
    import soundfile as sf
    w, _ = sf.read(tmp, dtype="float32")
    w = w[: 5 * 16000]

    import crepe
    from crepe import core

    # 先加载模型
    audio_cpu = torch.tensor(np.copy(w))[None].float()
    crepe.predict(audio_cpu, 16000, 320, 50, 1000, "full", batch_size=512,
                  device="cpu")
    print(f"crepe 加载完成, model={type(core.infer.model).__name__} "
          f"training={core.infer.model.training}")

    # ---- 1. 同一 frames 张量 -> model 两次 ----
    print("\n=== 1. 同一 frames -> model() 两次 (CPU) ===")
    gen = list(core.preprocess(audio_cpu, 16000, 320, 512, "cpu", True))
    frames = gen[0]
    print(f"  frames {tuple(frames.shape)} dtype={frames.dtype}")
    with torch.no_grad():
        o1 = core.infer(frames.clone(), model="full")
        o2 = core.infer(frames.clone(), model="full")
    cmp("model logits", o1.numpy(), o2.numpy())

    # ---- 2. 同一 wav -> preprocess 两次 ----
    print("\n=== 2. 同一 wav -> preprocess 两次 ===")
    g1 = list(core.preprocess(audio_cpu, 16000, 320, 512, "cpu", True))
    g2 = list(core.preprocess(audio_cpu, 16000, 320, 512, "cpu", True))
    cmp("frames", g1[0].numpy(), g2[0].numpy())

    # ---- 3. 全 predict 两次 (CPU) ----
    print("\n=== 3. 同一 wav -> predict 两次 (CPU) ===")
    p1, _ = crepe.predict(audio_cpu, 16000, 320, 50, 1000, "full", batch_size=512,
                          device="cpu", return_periodicity=True)
    p2, _ = crepe.predict(audio_cpu, 16000, 320, 50, 1000, "full", batch_size=512,
                          device="cpu", return_periodicity=True)
    cmp("pitch(CPU)", p1.numpy(), p2.numpy())

    # ---- 4. 全 predict 两次 (CUDA) ----
    print("\n=== 4. 同一 wav -> predict 两次 (CUDA) ===")
    audio_gpu = audio_cpu.cuda()
    q1, _ = crepe.predict(audio_gpu, 16000, 320, 50, 1000, "full", batch_size=512,
                          device="cuda:0", return_periodicity=True)
    q2, _ = crepe.predict(audio_gpu, 16000, 320, 50, 1000, "full", batch_size=512,
                          device="cuda:0", return_periodicity=True)
    cmp("pitch(CUDA)", q1.cpu().numpy(), q2.cpu().numpy())


if __name__ == "__main__":
    main()
