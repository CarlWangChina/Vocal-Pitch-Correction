#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""评估对照: 同一首上跑 4 个基线, 判断 fixed 的绝对含义。

  ori_rt   : VAE 编码再解码原音频 (VAE 往返上限)
  flat_rt  : flat 经过 VAE 往返 (条件侧基线)
  flat_w   : flat 原始 wav (WORLD 拍平, 无 VAE)
  fixed    : 模型输出
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ENGINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ENGINE / "scripts"))
sys.path.insert(0, "/data/nfs/xiaoyu/audio_edit/audio_align_ace")

from eval_audio import mel_cos, f0_metrics, SR


def main():
    import torch, soundfile as sf, vae_fsq
    from preencode_song import encode_long
    sid = sys.argv[1]
    work = Path("/data/nfs/xiaoyu/audio_edit/pitch_dit_data/batch1") / sid
    outd = Path("/tmp/eval_pd/base") / sid
    outd.mkdir(parents=True, exist_ok=True)
    dev = "cuda:0"
    vae_fsq.VADIR = "/data/nfs/xiaoyu/audio_edit/models/ace-step/vae"
    vae = vae_fsq.load_vae(device=dev, dtype="float32")

    f0 = np.load(work / "f0.npy"); conf = np.load(work / "conf.npy")
    ori, _ = sf.read(work / "ori48k.wav", dtype="float32")
    flat, _ = sf.read(work / "flat48k.wav", dtype="float32")

    def lat2wav(lat):
        with torch.no_grad():
            w = vae_fsq.decode_chunked(torch.from_numpy(lat.copy()), vae)
        return w.numpy().T.mean(axis=1).astype(np.float32)

    res = {}
    with torch.no_grad():
        ori_lat = encode_long(vae, vae_fsq, ori)
        flat_lat = encode_long(vae, vae_fsq, flat)
    cands = {
        "ori_rt": lat2wav(ori_lat),
        "flat_rt": lat2wav(flat_lat),
        "flat_w": flat,
    }
    fixed_path = Path("/tmp/eval_pd/smoke") / sid / "fixed_lat.npy"
    if fixed_path.exists():
        cands["fixed"] = lat2wav(np.load(fixed_path))
    for k, w in cands.items():
        r = {"mel_cos_vs_ori": round(mel_cos(w, ori), 4)}
        r.update({kk: round(vv, 4) if isinstance(vv, float) else vv
                  for kk, vv in f0_metrics(w, f0, conf).items()})
        res[k] = r
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
