#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""audio_align_ace 推理: timeshift + outtune -> FSQ 码 -> VAE 解码 -> 48kHz 立体声。

用法:
    python infer.py --ckpt <ckpt> --timeshift a.m4a --outtune b.m4a \
        --out out.wav [--gpu 0] [--max-seconds 30] [--save-lat lat.npy]

注意环境: 特征抽取(SamoyeExtractor = whisper/hubert/crepe)在 audio_edit env,
VAE(diffusers)在 acestep env。若两套依赖装不进同一 env, 可先用 audio_edit 抽特征
落盘, 再用本脚本在 acestep 里只做 model.generate + VAE 解码(见 decode_latent.py)。
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np
import torch

_THREADS = os.environ.get("ALIGN_NUM_THREADS", "4")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, _THREADS)
torch.set_num_threads(int(_THREADS))

DEFAULT_ROOT = str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + ""
PREPROC_DIR = Path(os.environ.get(
    "ALIGN_PREPROC_DIR",
    str(Path(DEFAULT_ROOT) / "script" / "data_preprocess" / "audio_align"),
))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(1, str(PREPROC_DIR))

from model import FsqAlignConfig, FsqAlignModel  # noqa: E402
from dataset import build_feature  # noqa: E402
from vae_fsq import SR, decode_chunked as vae_decode, load_vae, notch_filter  # noqa: E402
from samoye_feats import SamoyeExtractor  # noqa: E402
from frame_rate import SR16  # noqa: E402
from preprocess_align import decode_audio  # noqa: E402

log = logging.getLogger("infer_ace")


def leading_silence_seconds(wav_ts, wav_ot, sr, thr):
    n = min(len(wav_ts), len(wav_ot))
    if n < sr:
        return 0.0
    n_sec = n // sr
    ts = wav_ts[: n_sec * sr].reshape(n_sec, sr)
    ot = wav_ot[: n_sec * sr].reshape(n_sec, sr)
    rms = np.maximum(np.sqrt(np.mean(ts ** 2, axis=1)),
                     np.sqrt(np.mean(ot ** 2, axis=1)))
    has_sound = rms >= thr
    if not has_sound.any():
        return 0.0
    return float(int(np.argmax(has_sound)))


def main():
    p = argparse.ArgumentParser(description="audio_align_ace 推理")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--timeshift", required=True)
    p.add_argument("--outtune", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--max-seconds", type=float, default=0)
    p.add_argument("--silence-thr", type=float, default=1e-3)
    p.add_argument("--root", default=DEFAULT_ROOT)
    p.add_argument("--samoye", default=None)
    p.add_argument("--ffmpeg", default="ffmpeg")
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    p.add_argument("--save-lat", default=None, help="把反量化 latent 存成 npy")
    p.add_argument("--notch", nargs="?", const="250,500", default="",
                   help="陷波去掉 VAE 载波伪影(逗号分隔频率Hz, 默认 250,500); 留空不启用")
    args = p.parse_args()

    notch_freqs = [float(x) for x in args.notch.split(",") if x.strip()] if args.notch else []

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    device = f"cuda:{args.gpu}"
    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    mc = cfg["model"]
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
    log.info("加载模型: %s (step %d)", args.ckpt, ck.get("step", 0))

    log.info("加载 VAE...")
    vae = load_vae(device=device, dtype=args.dtype)

    samoye = Path(args.samoye) if args.samoye else Path(args.root) / "samoye"
    extractor = SamoyeExtractor(samoye, device=device, need=("ppg", "vec", "f0"))

    # ---- 解码两个输入 ----
    log.info("解码 timeshift: %s", args.timeshift)
    wav16_ts = decode_audio(args.timeshift, SR16, args.ffmpeg)
    log.info("解码 outtune: %s", args.outtune)
    wav16_ot = decode_audio(args.outtune, SR16, args.ffmpeg)

    # ---- 裁剪开头静音 + 截断 ----
    trim_s = leading_silence_seconds(wav16_ts, wav16_ot, SR16, args.silence_thr)
    if trim_s > 0:
        off16 = int(trim_s * SR16)
        log.info("裁剪开头 %.2f 秒静音", trim_s)
        wav16_ts, wav16_ot = wav16_ts[off16:], wav16_ot[off16:]
    if args.max_seconds > 0:
        wav16_ts = wav16_ts[: int(args.max_seconds * SR16)]
        wav16_ot = wav16_ot[: int(args.max_seconds * SR16)]

    # ---- 抽特征 ----
    def feats(wav16):
        f0, pd = extractor.f0(wav16)
        return {"ppg": extractor.ppg(wav16), "vec": extractor.vec(wav16),
                "f0": f0, "pd": pd}

    log.info("抽取特征")
    ts_feat = feats(wav16_ts)
    ot_feat = feats(wav16_ot)

    T_50 = min(len(ts_feat["ppg"]), len(ot_feat["ppg"]))   # 50Hz
    T = T_50 // 2                                           # 25Hz 模型帧
    feat_ts = build_feature(ts_feat, T)
    feat_ot = build_feature(ot_feat, T)
    log.info("对齐到 25Hz 网格: %d 帧 (%.2fs)", T, T / 25.0)

    feat_ts_t = torch.from_numpy(feat_ts).float().unsqueeze(0).to(device)
    feat_ot_t = torch.from_numpy(feat_ot).float().unsqueeze(0).to(device)

    log.info("开始自回归采样 %d 帧 FSQ 码...", T)
    codes, latent = model.generate(feat_ts_t, feat_ot_t)   # (1,T,64), (1,T,64)
    latent = latent[0].cpu()                                # (T,64)

    if args.save_lat:
        np.save(args.save_lat, latent.numpy().astype(np.float32))
        log.info("latent 已存: %s", args.save_lat)

    log.info("VAE 解码...")
    wav = vae_decode(latent.to(device), vae, dtype=dtype)   # [2,S] @48kHz
    if notch_freqs:
        wav = notch_filter(wav, notch_freqs)
        log.info("陷波去载波: %s Hz", ",".join("%.1f" % f for f in notch_freqs))

    import soundfile as sf
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), wav.T.numpy(), SR)
    log.info("已写出: %s (%.2fs)", out, wav.shape[-1] / SR)


if __name__ == "__main__":
    main()
