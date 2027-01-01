#!/usr/bin/env python3
"""SiFi-GAN re-synthesis backend (替代 samoye SVC 的 synth 阶段).

与 samoye_resynth_refined.py 共用同一套 f0 目标逻辑（default 覆盖用户 f0、
tempo 逆映射到参考时间轴、octave 整八度对齐、f0-mode 提取器），区别只在
最后一步：不用 SVC 换音色，而是用 WORLD 分析用户原声的频谱包络/非周期成分，
按目标 f0 直接重合成（SiFi-GAN 24k 预训练声码器）。

产物: work/{stem}_sifigan_refined.wav (24k mono) + work/sifigan_stats.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))
WEIGHT = ROOT / "weight_init"
sys.path.insert(0, str(ROOT / "script/data_preprocess"))
sys.path.insert(0, str(WEIGHT))
sys.path.insert(0, "/data/nfs/xiaoyu/pf_pkgs")
SIF = "/data/nfs/xiaoyu/pfh/sif/SiFiGAN-main"
sys.path.insert(0, SIF)
CK = "/data/nfs/xiaoyu/pfh/sif/sifigan_ck/model+stats"

ALPHA24 = 0.466
FRAME_MS = 5.0
SR = 24000
HOP = 120


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def f0_200_from_100(f0_100, n200):
    """100Hz(10ms) f0 -> 200Hz(5ms) 帧, 线性插值 (0 保持 0)."""
    x = np.arange(len(f0_100)) * 2.0
    y = np.arange(n200) * 1.0
    out = np.interp(y, x, f0_100)
    near = np.clip(np.round(y / 2.0).astype(int), 0, len(f0_100) - 1)
    out[f0_100[near] <= 0] = 0.0
    return out.astype(np.float64)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work-dir", required=True)
    p.add_argument("--gpu", type=int, default=2)
    p.add_argument("--map-file", default="ts_map_refined.npy")
    p.add_argument("--tempo", type=int, default=0)
    p.add_argument("--octave", type=int, default=0)
    p.add_argument("--f0-mode", default="crepe",
                   choices=("crepe", "rmvpe", "hybrid"))
    args = p.parse_args()
    tempo = bool(args.tempo)
    octave_on = bool(args.octave)
    t0 = time.time()
    work = Path(args.work_dir)
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(args.gpu)

    # 共用 samoye 那份 f0 目标函数 (extract_f0_by_mode)
    import samoye_resynth_refined as sref
    torch.set_default_dtype(torch.float32)
    ac = sref.ac
    ac.DEVICE = device

    stem = json.loads((work / "pair_meta.json").read_text(encoding="utf-8"))["stem"]
    user_wav = work / "target_input.wav"
    ref_wav = work / "reference_input.wav"

    f0_user, f0s_user = sref.extract_f0_by_mode(user_wav, args.f0_mode, device)
    f0_ref, f0s_ref = sref.extract_f0_by_mode(ref_wav, args.f0_mode, device)
    n_user = len(f0_user)
    if len(f0_user) == 0 or len(f0_ref) == 0:
        raise ValueError("empty pitch track")

    amap = np.load(work / args.map_file).astype(np.int64)
    extra = {}
    inv = env25 = None
    if tempo:
        from tempo_warp import build_inverse_map
        feat_ref = np.load(work / "reference_feature.npy")
        n_ref25 = int(feat_ref.shape[0])
        inv, env25, j_lo, j_hi = build_inverse_map(amap, n_user // 4, n_ref25)
        n_out = int(len(inv) * 4)
        f0_out = np.zeros(n_out, dtype=np.float32)
        take = min(n_out, len(f0_ref))
        f0_out[:take] = f0_ref[:take]
        env = np.zeros(n_out, dtype=np.float32)
        env_ne = min(n_out, 4 * len(env25))
        env[:env_ne] = np.repeat(env25, 4)[:env_ne]
        f0_out *= env
        n_over = int((f0_out > 0).sum())
        extra = {"tempo_mode": True, "ref_frames": int(n_ref25),
                 "ref_span_frames": [j_lo, j_hi], "out_frames": int(n_out)}
    else:
        i = np.arange(n_user)
        t = np.clip(i // 4, 0, len(amap) - 1)
        j = np.clip(amap[t] * 4 + (i % 4), 0, len(f0_ref) - 1)
        ref_vals = f0_ref[j]
        covered = ((i // 4) < len(amap)) & (amap[t] >= 0)
        voiced_ref = ref_vals > 0
        f0_out = f0_user.copy()
        f0_out[covered & voiced_ref] = ref_vals[covered & voiced_ref]
        n_over = int((covered & voiced_ref).sum())
        extra = {"tempo_mode": False}

    oct_stats = None
    if octave_on:
        from octave_align import octave_shift_l1, scale_f0
        k, oct_stats = octave_shift_l1(f0_user, f0_ref, amap, max_k=2)
        f0_out = scale_f0(f0_out, k)
        oct_stats["mode"] = "tempo" if tempo else "default"
        extra["octave"] = oct_stats

    # ---- SiFi-GAN ----
    import pyworld as pw
    import pysptk
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from joblib import load as jload
    from scipy.signal import resample_poly
    from sifigan.utils.features import SignalGenerator, dilated_factor

    cfg = OmegaConf.load(f"{SIF}/sifigan/bin/config/anasyn.yaml")
    cfg.sample_rate = SR; cfg.frame_period = FRAME_MS; cfg.mcep_dim = 39; cfg.mcap_dim = 19
    cfg.aux_feats = ["mcep", "bap"]; cfg.dense_factors = [0.5, 1, 4, 8]
    cfg.df_f0_type = "cf0"; cfg.sine_f0_type = "cf0"
    cfg.sine_amp = 0.1; cfg.noise_amp = 0.003; cfg.signal_types = ["sine"]
    cfg.f0_floor = 60; cfg.f0_ceil = 1000
    model = instantiate(OmegaConf.load(f"{SIF}/sifigan/bin/config/generator/sifigan.yaml"))
    sd = torch.load(f"{CK}/sifigan_libritts-r-clean+nus-48e_checkpoint-1000000steps.pkl",
                    map_location="cpu")
    model.load_state_dict(sd["model"]["generator"])
    model.remove_weight_norm(); model.eval().to(device)
    scaler = jload(f"{CK}/libritts_r_clean+nus-48e_train_no_dev.joblib")
    siggen = SignalGenerator(sample_rate=SR, hop_size=HOP, sine_amp=cfg.sine_amp,
                             noise_amp=cfg.noise_amp, signal_types=cfg.signal_types)
    log("SiFiGAN loaded")

    wav, sr = sf.read(str(user_wav), dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if sr != 48000:
        # 统一到 48k 再按老流程 1/2 降到 24k
        from math import gcd
        g = gcd(int(sr), 48000)
        wav = resample_poly(wav, 48000 // g, int(sr) // g).astype(np.float32)
    x = resample_poly(wav, 1, 2).astype(np.float64)
    f0_u, t = pw.harvest(x, SR, f0_floor=cfg.f0_floor, f0_ceil=cfg.f0_ceil,
                         frame_period=FRAME_MS)
    sp = pw.cheaptrick(x, f0_u, t, SR)
    ap = pw.d4c(x, f0_u, t, SR)
    mcep = pysptk.sp2mc(sp, order=cfg.mcep_dim, alpha=ALPHA24)
    bap = pw.code_aperiodicity(ap, SR)
    n = len(t)
    if tempo:
        # 节奏修正: 输出时间轴 = 参考时间轴, 把用户的频谱包络按逆映射搬过去
        from tempo_warp import warp_features
        mcep = warp_features(mcep, inv, fps_ratio=8)
        bap = warp_features(bap, inv, fps_ratio=8)
        n = int(len(inv) * 8)
    f0s = f0_200_from_100(f0_out, n)
    voiced = f0s > 0
    cf0 = f0s.copy()
    if voiced.any():
        idx = np.arange(n); nz = np.where(voiced)[0]
        cf0 = np.interp(idx, nz, f0s[nz])
        cf0[:nz[0]] = f0s[nz[0]]; cf0[nz[-1]:] = f0s[nz[-1]]
    c = np.concatenate([scaler["mcep"].transform(mcep),
                        scaler["bap"].transform(bap)], axis=1).astype(np.float32)
    dfs = []
    us = np.cumprod([5, 4, 3, 2])
    for df, u in zip(cfg.dense_factors, us):
        dfa = dilated_factor(cf0[:, None].copy(), SR, df)
        dfs.append(np.repeat(dfa, u, axis=0).T)
    f0_t = torch.tensor(cf0, dtype=torch.float32).view(1, 1, -1).to(device)
    c_t = torch.FloatTensor(c).unsqueeze(0).transpose(2, 1).to(device)
    dfs_t = [torch.FloatTensor(d).view(1, 1, -1).to(device) for d in dfs]
    with torch.no_grad():
        in_sig = siggen(f0_t).float()
        y = model(in_sig, c_t, dfs_t)[0]
    y = y.view(-1).cpu().numpy().astype(np.float32)
    # 时长口径: 目标 f0 覆盖的时长 (default=用户时长, tempo=参考时长)
    n_keep = min(len(y), int(round(len(f0_out) * 0.01 * SR)))
    y = y[:n_keep]
    # 与 samoye 同一档峰值: 只对超 1.0 的整体缩到 0.99 (不硬削波)
    pk = float(np.max(np.abs(y))) if len(y) else 0.0
    gain = 1.0
    if pk > 1.0:
        gain = 0.99 / pk
        y = y * gain
    dst = work / f"{stem}_sifigan_refined.wav"
    sf.write(str(dst), y, SR, subtype="FLOAT")

    stats = {
        "stem": stem, "output": str(dst), "sr": SR, "backend": "sifigan",
        "peak_raw": round(pk, 3), "gain": round(gain, 4),
        "seconds": round(len(y) / SR, 1),
        "f0_frames_total": int(len(f0_out)),
        "f0_frames_overwritten": n_over,
        "f0_overwrite_fraction": round(n_over / max(len(f0_out), 1), 3),
        "user_f0_voiced_fraction": round(float((f0_user > 0).mean()), 3),
        "wall_seconds": round(time.time() - t0, 1),
        "f0_mode": args.f0_mode,
        **extra,
    }
    if f0s_ref is not None:
        stats["f0_extractor_ref"] = f0s_ref
    if f0s_user is not None:
        stats["f0_extractor_user"] = f0s_user
    if oct_stats is not None:
        stats["octave"] = oct_stats
    (work / "sifigan_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log(f"sifigan done {stats['seconds']}s -> {dst}")
    print(json.dumps({"ok": True, **stats}, ensure_ascii=False))


if __name__ == "__main__":
    main()
