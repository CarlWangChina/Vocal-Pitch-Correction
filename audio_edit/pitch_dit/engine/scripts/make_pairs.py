#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""组装训练 npz: 对一条 (ori wav, 已产出的 flat/f0/conf) 打包成训练契约。

输入（同 stem）:
  <work>/<stem>_ori.wav        48k 原唱（目标侧）
  <work>/<stem>_flat.wav       拍平重合成（条件侧, make_flat_mel.py 产出）
  <work>/<stem>_f0.npy         100Hz f0（ori 侧）
  <work>/<stem>_conf.npy       100Hz conf
输出:
  <out>/<sid>.npz {ori_latent, flat_latent, f0_pack, chunk_mask, meta}

GPU 分片: --gpu i --n-gpu N 处理第 i 片（按 id 排序后取模）。
两路 latent 都走 ACE VAE（fp32, 25Hz 分窗），帧数天然一致（同长音频）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def encode_all(vae_dir, wavs, gpu):
    sys.path.insert(0, "/data/nfs/xiaoyu/audio_edit/audio_align_ace")
    import torch
    import soundfile as sf
    import vae_fsq
    vae_fsq.VADIR = vae_dir
    vae = vae_fsq.load_vae(device=f"cuda:{gpu}", dtype="float32")
    out = []
    for w in wavs:
        wav, sr = sf.read(w, dtype="float32", always_2d=True)
        assert sr == 48000
        t = torch.from_numpy(wav.mean(axis=1)).float()[None]
        with torch.no_grad():
            lat = vae_fsq.encode(t, vae)
        out.append(lat.squeeze(0).cpu().numpy().astype(np.float32))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vae-dir", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--n-gpu", type=int, default=1)
    args = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # engine/
    from pitchdit.f0_features import f0_pack_from_f0

    work, out = Path(args.work), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stems = sorted({p.name[:-9] for p in work.glob("*_flat.wav")})
    mine = [s for i, s in enumerate(stems) if i % args.n_gpu == args.gpu]

    import soundfile as sf  # noqa: F401
    for stem in mine:
        dst = out / f"{stem}.npz"
        if dst.exists():
            continue
        ori_wav = work / f"{stem}_ori.wav"
        flat_wav = work / f"{stem}_flat.wav"
        f0 = np.load(work / f"{stem}_f0.npy")
        conf = np.load(work / f"{stem}_conf.npy")
        (ori_lat,), (flat_lat,) = encode_all(
            args.vae_dir, [str(ori_wav), str(flat_wav)], args.gpu)
        T = min(len(ori_lat), len(flat_lat), (len(f0) + 3) // 4)
        pack = f0_pack_from_f0(f0, conf)
        # 对齐 latent 帧数（VAE 下采样比 1920:1 → 25Hz；pack 与 latent 同窗 25Hz）
        mask = np.ones(T, dtype=np.float32)
        np.savez(dst,
                 ori_latent=ori_lat[:T], flat_latent=flat_lat[:T],
                 f0_pack=pack[:T], chunk_mask=mask,
                 meta=json.dumps({"stem": stem, "sr": 48000, "frames": int(T)}))
        print("done", stem, T)


if __name__ == "__main__":
    main()
