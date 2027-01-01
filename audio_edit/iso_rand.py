#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""逐段隔离随机源: 特征 / RVQ / generate / VAE 解码。

在同一进程内对同一输入重复两遍每段, 看哪一段开始分叉。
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

import dataset as _ds
import model as _md
from model import RvqAlignConfig, RvqAlignModel
from samoye_feats import SamoyeExtractor
from vae_fsq import load_vae, encode_chunked, decode_chunked, SR
from rvq_codebook import load_codebook, rvq_encode

assert "ace_rvq" in _md.__file__ and "ace_rvq" in _ds.__file__


def d(tag, a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.shape != b.shape:
        print(f"  {tag:20s} 形状不同 {a.shape} vs {b.shape}")
        return
    x = np.abs(a - b)
    print(f"  {tag:20s} max|Δ|={x.max():12.6g} mean|Δ|={x.mean():10.4g} "
          f"{'一致' if x.max() == 0 else '不一致'}")


def main():
    dev = "cuda:0"
    tmp = "/tmp/_iso.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i",
                    str(ROOT / "test_audio/197644.orig.m4a"), "-vn", "-ac", "1",
                    "-ar", "16000", "-c:a", "pcm_s16le", tmp], check=True)
    import soundfile as sf
    w16, _ = sf.read(tmp, dtype="float32")
    w16 = w16[: 10 * 16000]

    print(f"输入 {len(w16)/16000:.1f}s")

    # --- 1. 特征 ---
    print("\n=== 1. 特征提取 ===")
    ext = SamoyeExtractor(ROOT / "samoye", device=dev, need=("ppg", "vec", "f0"))
    p1, p2 = ext.ppg(w16), ext.ppg(w16)
    v1, v2 = ext.vec(w16), ext.vec(w16)
    (a1, q1), (a2, q2) = ext.f0(w16), ext.f0(w16)
    d("ppg", p1, p2)
    d("vec", v1, v2)
    d("f0", a1, a2)
    d("pd", q1, q2)
    del ext
    torch.cuda.empty_cache()

    # --- 2. VAE 编码 + RVQ ---
    print("\n=== 2. VAE encode + RVQ ===")
    w48 = np.asarray(common.decode48_stereo(ROOT / "test_audio/197644.orig.m4a"))[:, : 10 * SR]
    t48 = torch.from_numpy(np.ascontiguousarray(w48)).float().to(dev)
    vae = load_vae(device=dev, dtype="float32")
    cb = load_codebook(str(ROOT / "audio_align_ace_rvq/rvq_codebook.npy"), device=dev)
    with torch.no_grad():
        l1 = encode_chunked(t48, vae, torch.float32)
        l2 = encode_chunked(t48, vae, torch.float32)
    c1, c2 = rvq_encode(l1, cb), rvq_encode(l2, cb)
    d("vae latent", l1.cpu().numpy(), l2.cpu().numpy())
    d("rvq codes", c1, c2)

    # --- 3. generate(同一份特征与码) ---
    print("\n=== 3. generate ===")
    obj = torch.load(str(ROOT / "models/audio_align_ace_rvq/latest.pt"),
                     map_location="cpu", weights_only=False)
    mc = obj["config"]["model"]
    cfg = RvqAlignConfig(
        d_model=mc["d_model"], n_head=mc["n_head"], n_enc_layers=mc["n_enc_layers"],
        n_dec_layers=mc["n_dec_layers"], d_ff=mc["d_ff"], dropout=mc["dropout"],
        ppg_dim=mc["ppg_dim"], vec_dim=mc["vec_dim"], mel_dim=mc["mel_dim"],
        latent_dim=mc["latent_dim"], num_quantizers=mc["num_quantizers"],
        codebook_size=mc["codebook_size"], f0_bins=mc["f0_bins"],
        rope_base=mc["rope_base"], max_seq_len=mc["max_seq_len"],
        rvq_codebook_path=str(ROOT / "audio_align_ace_rvq/rvq_codebook.npy"))
    net = RvqAlignModel(cfg).to(dev).eval()
    net.load_state_dict(obj["model"])
    del obj

    from dataset import build_feature
    T = min(len(p1) // 2, 250)
    f = build_feature({"ppg": p1, "vec": v1, "f0": a1, "pd": q1,
                       "mel": common.log_mel_np(w16)}, T)
    ft = torch.from_numpy(f).float().unsqueeze(0).to(dev)
    ct = torch.from_numpy(c1[:, :T].T).long().unsqueeze(0).to(dev)
    with torch.no_grad():
        _, _, L1 = net.generate(ft, ft, ct, ct, readout="proj")
        _, _, L2 = net.generate(ft, ft, ct, ct, readout="proj")
    d("latent", L1[0].cpu().numpy(), L2[0].cpu().numpy())

    # --- 4. VAE 解码 ---
    print("\n=== 4. VAE decode ===")
    with torch.no_grad():
        w1 = decode_chunked(L1[0].float(), vae, torch.float32)
        w2 = decode_chunked(L1[0].float(), vae, torch.float32)
    d("decoded wav", w1.cpu().numpy(), w2.cpu().numpy())


if __name__ == "__main__":
    main()
