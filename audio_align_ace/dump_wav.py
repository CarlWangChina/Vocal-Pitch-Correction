#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把模型输出 + gt 参考解码成 wav 落盘, 供 ffmpeg showspectrumpic 出频谱图。"""
import os
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from vae_fsq import SR, decode_chunked as vae_decode, fsq_decode, load_scale, load_vae

CACHE = Path(str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/data/cache")
SCALE = Path(str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/audio_align_ace/fsq_scale.npy")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--step-dir", required=True)
    p.add_argument("--sid", required=True)
    p.add_argument("--out-base", required=True)
    p.add_argument("--max-frames", type=int, default=750)
    p.add_argument("--threads", type=int, default=16)
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    scale = load_scale(SCALE)
    vae = load_vae(device="cpu", dtype="float32")
    step = Path(args.step_dir)

    pred_codes = torch.from_numpy(np.load(step / f"{args.sid}_codes.npy")[: args.max_frames])
    with np.load(CACHE / "ori" / f"{args.sid}.npz", allow_pickle=False) as z:
        gt_codes = torch.from_numpy(z["fsq_codes"][: args.max_frames])
    T = min(pred_codes.shape[0], gt_codes.shape[0])
    pred_lat = fsq_decode(pred_codes[:T], scale, 17)
    gt_lat = fsq_decode(gt_codes[:T], scale, 17)

    print(f"解码 {args.sid} 模型输出 ...", flush=True)
    base_wav = vae_decode(pred_lat, vae, dtype=torch.float32)
    print(f"解码 {args.sid} gt 参考 ...", flush=True)
    ref_wav = vae_decode(gt_lat, vae, dtype=torch.float32)

    m = f"{args.out_base}_model.wav"
    r = f"{args.out_base}_ref.wav"
    sf.write(m, base_wav.T.numpy(), SR)
    sf.write(r, ref_wav.T.numpy(), SR)
    print(f"saved {m}\nsaved {r}")


if __name__ == "__main__":
    main()
