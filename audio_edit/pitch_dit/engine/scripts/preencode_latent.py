#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""音频 → ACE VAE latent (25Hz, 64ch)。

用法: python preencode_latent.py --vae-dir <dir> --in <audio 48k wav> --out <npz-key-prefix>
复用已部署的 audio_align_ace/vae_fsq.load_vae / encode（VAE 权重在
/data/nfs/xiaoyu/audio_edit/models/ace-step/vae）。
输入必须 48k 单声道 wav（调用方先 ffmpeg 归一）。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vae-dir", required=True)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True, help="输出 .npy (T,64)")
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    sys.path.insert(0, "/data/nfs/xiaoyu/audio_edit/audio_align_ace")
    import torch  # noqa: E402
    import soundfile as sf  # noqa: E402
    import vae_fsq  # noqa: E402

    vae_fsq.VADIR = args.vae_dir
    vae = vae_fsq.load_vae(device=f"cuda:{args.gpu}", dtype="float32")
    wav, sr = sf.read(args.inp, dtype="float32", always_2d=True)
    assert sr == 48000, f"需要 48k，得到 {sr}"
    wav = wav.mean(axis=1)
    t = torch.from_numpy(wav).float()[None]
    with torch.no_grad():
        lat = vae_fsq.encode(t, vae)  # (1,T,64)
    lat = lat.squeeze(0).cpu().numpy().astype(np.float32)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, lat)
    print(json_ok(lat.shape))


def json_ok(shape):
    import json
    return json.dumps({"ok": True, "shape": list(shape)})


if __name__ == "__main__":
    main()
