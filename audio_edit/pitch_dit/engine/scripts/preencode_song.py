#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""单首制备（GPU 部分）: prepare_song 的输出 → VAE 双路 latent → 训练 npz。

输入  <work>/<stem>/{ori48k.wav, flat48k.wav, f0.npy, conf.npy}
输出  <work>/<stem>/pair.npz:
  ori_latent  (T,64) float32   目标 latent（25Hz, T=帧数）
  flat_latent (T,64) float32   条件 latent
  f0_pack     (T,31) float32
  chunk_mask  (T,)   float32
VAE 分窗编码（复用 audio_align_ace/vae_fsq；20s 窗, 5s overlap, 边缘 fade）。
幂等: pair.npz 已存在且 --force 未给则跳过。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ENGINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ENGINE / "scripts"))
sys.path.insert(0, str(ENGINE))                    # pitchdit.f0_features
sys.path.insert(0, "/data/nfs/xiaoyu/audio_edit/audio_align_ace")

SR = 48000
LAT_HZ = 25
WIN_S, OVL_S = 20.0, 5.0



def _encode_batch(vae, x: "torch.Tensor") -> "torch.Tensor":
    """[B,2,L] → [B,T,64]（与 vae_fsq.encode 逐样本一致）。"""
    import torch
    dev = next(vae.parameters()).device
    with torch.inference_mode():
        z = vae.encode(x.to(device=dev, dtype=torch.float32)).latent_dist.mode()
    return z.transpose(1, 2)  # [B, 64, T] -> [B, T, 64]


def encode_long(vae, vae_fsq, wav: np.ndarray, batch_win: int = 1) -> np.ndarray:
    """[S] 48k → (T,64) fp32；20s 窗 + 5s overlap + 线性 crossfade。

    v2: 窗收集后按 batch_win 批量前向（[B,2,L]），编码墙钟 ~3x 快于逐窗。
    """
    import torch
    L = int(WIN_S * SR)
    step = int((WIN_S - OVL_S) * SR)
    if len(wav) <= L:
        lat = vae_fsq.encode(torch.from_numpy(np.stack([wav, wav])), vae)
        return lat.float().cpu().numpy()
    pos = 0
    outs = []
    buf = []

    def _flush(b):
        x = torch.from_numpy(np.stack([np.stack([c, c]) for _, c in b]))  # [B,2,L]
        z = _encode_batch(vae, x)  # [B,T,64]
        z = z.float().cpu().numpy()
        for (p, _), lat in zip(b, z):
            outs.append((p, lat))

    while pos < len(wav):
        chunk = wav[pos:pos + L]
        if len(chunk) < L:
            pad = np.zeros(L - len(chunk), dtype=np.float32)
            chunk = np.concatenate([chunk, pad])
        buf.append((pos, chunk))
        if len(buf) >= batch_win:
            _flush(buf); buf = []
        if pos + L >= len(wav):
            break
        pos += step
    if buf:
        _flush(buf)
    T = outs[-1][0] // (SR // LAT_HZ) + len(outs[-1][1])
    T = min(T, int(np.ceil(len(wav) / (SR / LAT_HZ))))
    acc = np.zeros((T, 64), dtype=np.float64)
    wsum = np.zeros((T, 1), dtype=np.float64)
    fhl = (SR // LAT_HZ)               # samples per latent frame
    for pos, lat in outs:
        t0 = pos // fhl
        n = min(len(lat), T - t0)
        if n <= 0:
            continue
        w = np.ones(n, dtype=np.float64)
        ramp = int(OVL_S * LAT_HZ)
        if ramp * 2 < n:
            w[:ramp] = np.linspace(0.1, 1.0, ramp)
            w[-ramp:] = np.linspace(1.0, 0.1, ramp)
        acc[t0:t0 + n] += lat[:n] * w[:, None]
        wsum[t0:t0 + n] += w[:, None]
    return (acc / np.maximum(wsum, 1e-6)).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--stem", required=True)
    ap.add_argument("--vae-dir", default="/data/nfs/xiaoyu/audio_edit/models/ace-step/vae")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    import torch
    import soundfile as sf
    import vae_fsq
    from pitchdit.f0_features import f0_pack_from_f0   # 包内路径, engine 已在 sys.path

    d = Path(args.work) / args.stem
    done = d / "pair.npz"
    if done.exists() and not args.force:
        print(f"skip {args.stem}", flush=True)
        return
    f0 = np.load(d / "f0.npy")
    conf = np.load(d / "conf.npy")
    ori, sr = sf.read(d / "ori48k.wav", dtype="float32")
    flat, _ = sf.read(d / "flat48k.wav", dtype="float32")
    assert sr == SR

    dev = f"cuda:{args.gpu}"
    vae_fsq.VADIR = args.vae_dir
    vae = vae_fsq.load_vae(device=dev, dtype="float32")
    with torch.no_grad():
        ori_lat = encode_long(vae, vae_fsq, ori)
        flat_lat = encode_long(vae, vae_fsq, flat)

    T = min(len(ori_lat), len(flat_lat), len(f0))
    pack25 = f0_pack_from_f0(f0[:T], conf[:T])     # (T25,31), 内部按 4:1 池化
    mask25 = (conf[:T] > 0).astype(np.float32)     # vflag; 池化到 25Hz
    if len(mask25) % 4:
        padn = 4 - len(mask25) % 4
        mask25 = np.concatenate([mask25, np.zeros(padn, np.float32)])
    mask25 = mask25.reshape(-1, 4).mean(axis=1)
    T25 = min(len(ori_lat), len(flat_lat), len(pack25), len(mask25))
    np.savez(done, ori_latent=ori_lat[:T25].astype(np.float32),
             flat_latent=flat_lat[:T25].astype(np.float32),
             f0_pack=pack25[:T25].astype(np.float32),
             chunk_mask=mask25[:T25].astype(np.float32))
    print(f"ok {args.stem} T25={T25}", flush=True)


if __name__ == "__main__":
    main()
