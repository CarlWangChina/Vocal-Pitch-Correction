#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""诊断6: 输出旋律跟不跟 target —— "先按 target 音高 WORLD 重合成，再交给模型" 是否更好。

变体:
  A 现状   flat@target_med(常数 f0) + pack=target
  P 预变调 flat 用 WORLD 直接以 f0=target 合成（即用户音色、目标旋律）+ pack=target
  Q 预变调 + pack=user 原旋律（对照: 看模型会不会按 pack 覆盖掉已变调的）
用法: python diag6_prepitch.py <name> [gpu]
"""
import json, sys
from pathlib import Path
import numpy as np
import torch
import soundfile as sf
import pyworld as pw

ENGINE = Path("/data/nfs/xiaoyu/audio_edit/pitch_dit/engine")
sys.path.insert(0, str(ENGINE / "scripts")); sys.path.insert(0, str(ENGINE))
sys.path.insert(0, "/data/nfs/xiaoyu/audio_edit/audio_align_ace")
sys.path.insert(0, "/data/code/PythonProjects/pitchfix/weight_init")

SR = 48000
dev = "cuda:0"
torch.cuda.set_device(0)

import tune_pipeline as tp
import vae_fsq
import make_flat_mel as mfm
from preencode_song import encode_long
from eval_audio import build_model, load_cfg

name = sys.argv[1]
cfg_path = str(ENGINE / "configs/pitchdit_b1_eval.yaml")
ckpt = str(ENGINE / "runs/pitchdit_b2/best.pt")
cfg = load_cfg(cfg_path)

BASE = Path("/data/nfs/xiaoyu/audio_test_11_out") / f"{name}__default"
WORK = BASE / "work"
OUT = Path("/data/nfs/xiaoyu/audio_edit/pitch_dit/tune_out_11/diag6") / name
OUT.mkdir(parents=True, exist_ok=True)

x, sr = sf.read(str(WORK / "target_input.wav"), dtype="float32", always_2d=True)
x = x.mean(1)
n100 = len(x) * 100 // SR
f0u_r = tp.rmvpe_100(WORK / "target_input.wav", dev)[:n100]
f0r_r = tp.rmvpe_100(WORK / "reference_input.wav", dev)
f0u_f, cf = mfm.extract_f0_conf(x, SR)
f0u_f = np.asarray(f0u_f[:n100], np.float32)
if len(f0u_f) < n100:
    f0u_f = np.concatenate([f0u_f, np.zeros(n100 - len(f0u_f), np.float32)])
am = np.load(WORK / "ts_map_refined.npy").astype(np.int64)

f0t = tp.map_ref_f0_to_user(f0r_r, am, n100, voiced_user=(f0u_r > 0))
k, st = tp.octave_adapt_k(f0u_r, f0t)
if k:
    f0t = f0t * (2.0 ** (-k))
f0t[f0u_r <= 0] = 0
med_tgt = float(np.median(f0t[f0t > 0]))
print(f"k={k} med_tgt={med_tgt:.1f}", flush=True)


def world_resynth(x, f0_for_synth, f0_for_analysis):
    """用 f0_for_analysis 做 sp/ap 分析，用 f0_for_synth 合成。"""
    x64 = x.astype(np.float64)
    hop = SR // 100
    _t, t = pw.dio(x64, SR, frame_period=hop / SR * 1000)
    n = min(len(t), len(f0_for_analysis))
    f0a = np.zeros(len(t), dtype=np.float64)
    f0a[:n] = f0_for_analysis[:n]
    sp = pw.cheaptrick(x64, f0a, t, SR)
    ap = pw.d4c(x64, f0a, t, SR)
    f0s = np.zeros(len(t), dtype=np.float64)
    m = min(len(t), len(f0_for_synth))
    f0s[:m] = f0_for_synth[:m]
    y = pw.synthesize(f0s, sp, ap, SR, frame_period=hop / SR * 1000)
    return y.astype(np.float32)[: len(x)]


flat_now, _ = tp.flatten_with_f0(x, f0u_f, med=med_tgt)
flat_pre = world_resynth(x, f0t, f0u_f)

vae_fsq.VADIR = cfg["model"]["vae_dir"]
vae = vae_fsq.load_vae(device=dev, dtype="float32")
flats = {}
for key, wav in (("A_now", flat_now), ("P_pre", flat_pre)):
    with torch.no_grad():
        flats[key] = encode_long(vae, vae_fsq, wav.astype(np.float32))
del vae; torch.cuda.empty_cache()

variants = {"A_now": ("A_now", f0t), "P_pre_pack_target": ("P_pre", f0t),
            "Q_pre_pack_user": ("P_pre", f0u_f)}

model, _ = build_model(cfg_path, ckpt, dev)
lats = {}
for key, (fk, f0c) in variants.items():
    pack, mask = tp.build_f0_pack(f0c, (f0c > 0).astype(np.float32))
    T = min(len(flats[fk]), len(pack), len(mask))
    lats[key] = tp.sample_windows(model, flats[fk][:T], pack[:T], mask[:T], dev, steps=8, seed=0)
    print("sampled", key, lats[key].shape, flush=True)
del model; torch.cuda.empty_cache()

vae = vae_fsq.load_vae(device=dev, dtype="float32")
res = {}
for key in variants:
    with torch.no_grad():
        w = vae_fsq.decode_chunked(torch.from_numpy(lats[key]), vae)
        w = vae_fsq.notch_filter(w, freqs=(250.0, 500.0))
    p = OUT / f"{key}.wav"
    sf.write(str(p), w.numpy().T.astype(np.float32), SR, subtype="FLOAT")
    f0o = tp.rmvpe_100(p, dev)
    n = min(len(f0o), len(f0t))
    o, t = f0o[:n], f0t[:n]
    ms = (o > 0) & (t > 0)
    corr = None
    if ms.sum() > 50:
        la, lb = np.log2(o[ms]), np.log2(t[ms])
        if la.std() > 1e-6:
            corr = round(float(np.corrcoef(la, lb)[0, 1]), 3)
    res[key] = {"vs_target": tp.f0_stats(o, t), "contour_corr_out_vs_target": corr,
                "vs_user": tp.f0_stats(o, f0u_r)}
    print(key, json.dumps(res[key]["vs_target"], ensure_ascii=False), "corr", corr, flush=True)

# 也评一下 flat_pre 自身（不经模型）
f0p = tp.rmvpe_100(OUT / "flat_pre.wav", dev) if False else None
(OUT / "diag6.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
print("WROTE", OUT / "diag6.json")
