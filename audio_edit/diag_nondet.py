#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""定位推理非确定性来源: 特征提取 vs AR generate。

三组实验(同进程):
  A. 同一 wav 提取特征两次 -> ppg/vec/f0/mel 是否逐位一致
  B. 固定同一份特征, generate 两次 -> latent 是否一致
  C. 开 torch.use_deterministic_algorithms(True) 后重做 A/B

用法: python diag_nondet.py --wav test_audio/197644.orig.m4a
"""
from __future__ import annotations

import argparse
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

import model as _md
from model import RvqAlignConfig, RvqAlignModel
from samoye_feats import SamoyeExtractor

assert "ace_rvq" in _md.__file__


def diff(a, b, name):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        print(f"  {name:6s} 形状不同 {a.shape} vs {b.shape}")
        return
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    exact = int((d == 0).all())
    print(f"  {name:6s} shape={a.shape} max|Δ|={d.max():.6g} mean|Δ|={d.mean():.6g} "
          f"{'逐位一致' if exact else '不一致'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", default=str(ROOT / "test_audio/197644.orig.m4a"))
    ap.add_argument("--ckpt", default=str(ROOT / "models/audio_align_ace_rvq/latest.pt"))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=20.0)
    args = ap.parse_args()
    dev = f"cuda:{args.gpu}"

    import subprocess
    import soundfile as sf
    tmp = "/tmp/_diag_in.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", args.wav, "-vn",
                    "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", tmp], check=True)
    wav, _ = sf.read(tmp, dtype="float32")
    os.unlink(tmp)
    n = min(len(wav), int(args.seconds * 16000))
    wav = wav[:n]
    print(f"音频: {args.wav}  {n/16000:.2f}s")

    ext = SamoyeExtractor(ROOT / "samoye", device=dev, need=("ppg", "vec", "f0"))

    print("\n=== A. 特征提取两次(同进程) ===")
    f1 = {"ppg": ext.ppg(wav), "vec": ext.vec(wav)}
    f1["f0"], f1["pd"] = ext.f0(wav)
    f1["mel"] = common.log_mel_np(wav)
    f2 = {"ppg": ext.ppg(wav), "vec": ext.vec(wav)}
    f2["f0"], f2["pd"] = ext.f0(wav)
    f2["mel"] = common.log_mel_np(wav)
    for k in ("ppg", "vec", "f0", "pd", "mel"):
        diff(f1[k], f2[k], k)
    del ext
    torch.cuda.empty_cache()

    # ---- 组 B: 固定特征, generate 两次 ----
    print("\n=== B. 固定特征, generate 两次 ===")
    import dataset as _ds
    from dataset import build_feature
    assert "ace_rvq" in _ds.__file__

    obj = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    mc = obj["config"]["model"]
    cfg = RvqAlignConfig(
        d_model=mc["d_model"], n_head=mc["n_head"], n_enc_layers=mc["n_enc_layers"],
        n_dec_layers=mc["n_dec_layers"], d_ff=mc["d_ff"], dropout=mc["dropout"],
        ppg_dim=mc["ppg_dim"], vec_dim=mc["vec_dim"], mel_dim=mc["mel_dim"],
        latent_dim=mc["latent_dim"], num_quantizers=mc["num_quantizers"],
        codebook_size=mc["codebook_size"], f0_bins=mc["f0_bins"],
        rope_base=mc["rope_base"], max_seq_len=mc["max_seq_len"],
        rvq_codebook_path=str(ROOT / "audio_align_ace_rvq/rvq_codebook.npy"),
    )
    net = RvqAlignModel(cfg).to(dev).eval()
    net.load_state_dict(obj["model"])
    step = int(obj.get("step", 0))
    del obj
    print(f"  模型 step={step}")

    T = len(f1["ppg"]) // 2
    feat = build_feature(f1, T)
    ft = torch.from_numpy(feat).float().unsqueeze(0).to(dev)
    # 码: 用零码占位不足以代表真实, 这里只测 generate 自身的确定性,
    # 因此用同一份"假码"; 真实链路里码来自 VAE, 也是确定的给定输入。
    Q, V = cfg.num_quantizers, cfg.codebook_size
    codes = torch.randint(0, V, (1, T, Q), device=dev)

    lats = []
    for i in range(2):
        with torch.no_grad():
            _, _, lat = net.generate(ft, ft, codes, codes, readout="proj")
        lats.append(lat[0].cpu().numpy())
        print(f"  run{i+1}: latent {tuple(lats[-1].shape)} mean|Δ|(vs run1)="
              f"{np.abs(lats[-1]-lats[0]).mean():.6g}")
    diff(lats[0], lats[1], "latent")

    print("\n  --- 开 deterministic 后 ---")
    torch.use_deterministic_algorithms(True, warn_only=True)
    lats2 = []
    for i in range(2):
        with torch.no_grad():
            _, _, lat = net.generate(ft, ft, codes, codes, readout="proj")
        lats2.append(lat[0].cpu().numpy())
    diff(lats2[0], lats2[1], "latent")


if __name__ == "__main__":
    main()
