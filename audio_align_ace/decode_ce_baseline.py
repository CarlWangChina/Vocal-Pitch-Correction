#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把纯 CE 基线(无 GAN)的 8 首测试样本 generate → VAE 解码成 wav, 供听感验证音准。

纯 CE 基线 ckpt = models/audio_align_ace_gan/ckpts/step2000.pt(acc 0.426)。
test_output/audio_align_ace/2000/ 已被 cond-GAN eval 覆盖, 这里从 ckpt 重新生成。

只依赖 torch + diffusers(VAE) + soundfile, 特征直接读 cache npz, 无需 audio_edit env。
用法:
    python decode_ce_baseline.py [--ckpt ...] [--max-frames 0] [--gpu 0]
输出: test_output/audio_align_ace/ce_baseline_2000/{sid}_lat.npy + wav/{sid}.wav + wav/{sid}_notch.wav
"""
from __future__ import annotations

import os
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from model import FsqAlignConfig, FsqAlignModel  # noqa: E402
from dataset import build_feature, load_npz  # noqa: E402
from vae_fsq import SR, decode_chunked, load_vae, notch_filter  # noqa: E402

ROOT = str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + ""
CACHE = f"{ROOT}/data/cache"
TEST_IDS = ["181950", "188067", "197644", "200070", "201297", "202501", "203030", "203150"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=f"{ROOT}/models/audio_align_ace_gan/ckpts/step2000.pt")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--max-frames", type=int, default=0, help="0=整首, 否则截断到 N 帧(30s=750)")
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    p.add_argument("--out", default=f"{ROOT}/test_output/audio_align_ace/ce_baseline_2000")
    args = p.parse_args()

    torch.set_num_threads(8)
    device = f"cuda:{args.gpu}"
    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16

    # ---- 加载纯 CE 模型 ----
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    mc = ck["config"]["model"]
    model_cfg = FsqAlignConfig(
        d_model=mc["d_model"], n_head=mc["n_head"],
        n_enc_layers=mc["n_enc_layers"], n_dec_layers=mc["n_dec_layers"],
        d_ff=mc["d_ff"], dropout=mc["dropout"],
        ppg_dim=mc["ppg_dim"], vec_dim=mc["vec_dim"],
        latent_dim=mc["latent_dim"], fsq_levels=mc["fsq_levels"],
        rope_base=mc["rope_base"], max_seq_len=mc["max_seq_len"],
        fsq_scale_path=mc["fsq_scale_path"],
    )
    model = FsqAlignModel(model_cfg).to(device).eval()
    model.load_state_dict(ck["model"])
    print(f"已加载: {args.ckpt} (step {ck.get('step', '?')})", flush=True)

    vae = load_vae(device=device, dtype=args.dtype)
    out_dir = Path(args.out)
    wav_dir = out_dir / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)

    import soundfile as sf

    for sid in TEST_IDS:
        try:
            ts = load_npz(Path(CACHE), "timeshift", sid)
            ot = load_npz(Path(CACHE), "outtune", sid)
            ori = load_npz(Path(CACHE), "ori", sid)
            if "fsq_codes" not in ori:
                print(f"[{sid}] 缺 fsq_codes, 跳过", flush=True)
                continue
            T = min(len(ts["ppg"]) // 2, len(ot["ppg"]) // 2, len(ori["fsq_codes"]))
            if args.max_frames > 0:
                T = min(T, args.max_frames)
            feat_ts = torch.from_numpy(build_feature(ts, T)).float().unsqueeze(0).to(device)
            feat_ot = torch.from_numpy(build_feature(ot, T)).float().unsqueeze(0).to(device)

            print(f"[{sid}] 自回归采样 {T} 帧 ({T / 25.0:.1f}s)...", flush=True)
            codes, latent = model.generate(feat_ts, feat_ot)  # (1,T,64)
            lat = latent[0].cpu()                             # (T,64)
            np.save(out_dir / f"{sid}_lat.npy", lat.numpy().astype(np.float32))

            print(f"[{sid}] VAE 解码...", flush=True)
            wav = decode_chunked(lat.to(device), vae, dtype=dtype)  # [2,S]
            sf.write(str(wav_dir / f"{sid}.wav"), wav.T.numpy(), SR)
            wav_n = notch_filter(wav, (250.0, 500.0))
            sf.write(str(wav_dir / f"{sid}_notch.wav"), wav_n.T, SR)
            print(f"[{sid}] 已写出 {sid}.wav / {sid}_notch.wav ({wav.shape[-1] / SR:.1f}s)", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[{sid}] 失败: {e!r}", flush=True)

    print("完成。", flush=True)


if __name__ == "__main__":
    main()
