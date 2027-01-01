#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""切前空白后重跑 768 基线 30s 推理(8 首 TEST_IDS), VAE 解码输出 wav(纯 + notch)。

与 train.py infer_test_samples 的区别: 先用 f0/pd 特征检测两输入的开头静音,
裁掉前空白再从有声音处取 750 帧(30s)。这样 30s 预算全部落在有效内容上,
不被开头静音(如 181950 有 26s 静音)污染。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model import FsqAlignConfig, FsqAlignModel  # noqa: E402
from dataset import build_feature, load_npz  # noqa: E402
from vae_fsq import SR, decode_chunked as vae_decode, load_vae, notch_filter  # noqa: E402

TEST_IDS = ["181950", "188067", "197644", "200070", "201297", "202501", "203030", "203150"]
CKPT = str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/models/audio_align_ace/ckpts/latest.pt"
CACHE = Path(str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/data/cache")
OUT = Path(str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/test_output/audio_align_ace/768_trim/wav")
MAX_FRAMES = 750


def detect_trim_seconds(ts: dict, ot: dict) -> float:
    """用 f0/pd(100Hz) 检测两输入开头静音, 返回应裁剪的秒数。

    crepe 对静音段输出 sentinel f0≈991Hz + 极低 periodicity(pd≈0.003);
    有声音段 f0 落到正常范围(50-800Hz)且 pd>0.05。故判据 = f0 正常范围 & pd>0.05。
    """
    f0 = np.maximum(np.asarray(ts["f0"], np.float32), np.asarray(ot["f0"], np.float32))
    pd = np.maximum(np.asarray(ts["pd"], np.float32), np.asarray(ot["pd"], np.float32))
    n = min(len(f0), len(pd))
    n_sec = n // 100
    if n_sec < 1:
        return 0.0
    f0 = f0[: n_sec * 100].reshape(n_sec, 100)
    pd = pd[: n_sec * 100].reshape(n_sec, 100)
    has = ((f0 > 50.0) & (f0 < 800.0) & (pd > 0.05)).any(axis=1)
    if not has.any():
        return 0.0
    return float(int(np.argmax(has)))


def main():
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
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
    model = FsqAlignModel(model_cfg).cuda().eval()
    model.load_state_dict(ck["model"])
    print(f"加载模型: {CKPT} (step {ck.get('step', 0)})")

    vae = load_vae(device="cuda:0", dtype="float32")

    OUT.mkdir(parents=True, exist_ok=True)
    import soundfile as sf

    for sid in TEST_IDS:
        ts = load_npz(CACHE, "timeshift", sid)
        ot = load_npz(CACHE, "outtune", sid)
        ori = load_npz(CACHE, "ori", sid)
        T = len(ori["fsq_codes"])
        trim_s = detect_trim_seconds(ts, ot)
        off25 = int(trim_s * 25)
        feat_ts = build_feature(ts, T)[off25: off25 + MAX_FRAMES]
        feat_ot = build_feature(ot, T)[off25: off25 + MAX_FRAMES]
        Tout = feat_ts.shape[0]
        print(f"{sid}: trim {trim_s:.1f}s -> off25={off25}, 有效帧 {Tout} (%.1fs)" % (Tout / 25.0))

        if Tout == 0:
            print(f"  !!! {sid} 无有效内容, 跳过")
            continue

        feat_ts_t = torch.from_numpy(feat_ts).float().unsqueeze(0).cuda()
        feat_ot_t = torch.from_numpy(feat_ot).float().unsqueeze(0).cuda()
        codes, latent = model.generate(feat_ts_t, feat_ot_t)
        lat = latent[0].cuda()                                   # (T,64)

        wav = vae_decode(lat, vae, dtype=torch.float32)          # [2,S]
        sf.write(str(OUT / f"{sid}.wav"), wav.T.cpu().numpy(), SR)
        wn = notch_filter(wav, [250.0, 500.0])
        sf.write(str(OUT / f"{sid}_notch.wav"), wn.T.cpu().numpy(), SR)
        print(f"  已写出 {sid}.wav / {sid}_notch.wav ({wav.shape[-1] / SR:.2f}s)")

    print("ALL DONE")


if __name__ == "__main__":
    main()
