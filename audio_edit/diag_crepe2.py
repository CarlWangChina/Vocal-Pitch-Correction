#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""crepe.predict 内部的随机源精确定位 + ppg randn 验证。

1. model.training 状态
2. 两次 predict 的 probabilities 是否一致
3. 固定 probabilities -> postprocess 两次
4. postprocess 内部: viterbi 两次 / periodicity 两次
5. ppg: 把 torch.randn_like 换成 zeros 后是否变确定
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
    if a.shape != b.shape:
        print(f"  {tag:30s} 形状不同 {a.shape} vs {b.shape}")
        return
    d = np.abs(a - b)
    print(f"  {tag:30s} max|Δ|={d.max():12.6g} mean|Δ|={d.mean():10.4g} "
          f"{'逐位一致' if d.max() == 0 else '不一致'}")


def main():
    tmp = "/tmp/_c2.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i",
                    str(ROOT / "test_audio/197644.orig.m4a"), "-vn", "-ac", "1",
                    "-ar", "16000", "-c:a", "pcm_s16le", tmp], check=True)
    import soundfile as sf
    w, _ = sf.read(tmp, dtype="float32")
    w = w[: 5 * 16000]
    audio_cpu = torch.tensor(np.copy(w))[None].float()

    import crepe
    from crepe import core

    crepe.predict(audio_cpu, 16000, 320, 50, 1000, "full", batch_size=512,
                  device="cpu")
    m = core.infer.model
    print(f"model.training={m.training}  capacity={core.infer.capacity}")
    bn = m.conv1_BN
    print(f"conv1_BN.training={bn.training} running_mean[:3]={bn.running_mean[:3]}")

    print("\n=== 2. 两次 predict 的 probabilities ===")
    probs = []
    for _ in range(2):
        frame_list = list(core.preprocess(audio_cpu, 16000, 320, 512, "cpu", True))
        fr = frame_list[0]
        with torch.no_grad():
            pr = core.infer(fr, model="full")
        pr = pr.reshape(audio_cpu.size(0), -1, 360).transpose(1, 2)
        probs.append(pr.numpy())
    cmp("probabilities", probs[0], probs[1])

    print("\n=== 3. 固定 probabilities -> postprocess 两次 ===")
    p = torch.from_numpy(probs[0].copy())
    r1 = core.postprocess(p.clone(), 50, 1000, crepe.decode.viterbi, False, True)
    r2 = core.postprocess(p.clone(), 50, 1000, crepe.decode.viterbi, False, True)
    cmp("pitch", r1[0].numpy(), r2[0].numpy())
    cmp("periodicity", r1[1].numpy(), r2[1].numpy())

    print("\n=== 4. viterbi / periodicity 单独两次 ===")
    pp = torch.nn.functional.softmax(p.clone(), dim=1)
    b1, f1 = crepe.decode.viterbi(pp.clone())
    b2, f2 = crepe.decode.viterbi(pp.clone())
    cmp("viterbi bins", b1.numpy(), b2.numpy())
    cmp("viterbi freq", f1.numpy(), f2.numpy())
    pe1 = core.periodicity(pp.clone(), b1)
    pe2 = core.periodicity(pp.clone(), b1)
    cmp("periodicity()", pe1.numpy(), pe2.numpy())

    print("\n=== 5. ppg: randn_like 换成 0 后 ===")
    from samoye_feats import SamoyeExtractor
    ext = SamoyeExtractor(ROOT / "samoye", device="cuda:0", need=("ppg",))
    a1, a2 = ext.ppg(w), ext.ppg(w)
    cmp("ppg(原样, 两次)", a1, a2)

    _orig = torch.randn_like
    torch.randn_like = lambda t, **kw: torch.zeros_like(t)
    try:
        b1p, b2p = ext.ppg(w), ext.ppg(w)
        cmp("ppg(无噪声, 两次)", b1p, b2p)
        cmp("ppg(无噪声 vs 原样)", b1p, a1)
    finally:
        torch.randn_like = _orig


if __name__ == "__main__":
    main()
