#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""诊断3: flat 的 f0 来源 (rmvpe vs 训练同源 fastyin) × 拍平音域 (user 中位 vs target 中位)。

变体（同一首、同一 target f0 = rmvpe 映射后 octave-adapt）:
  F_r  flat@user_med, f0 来自 rmvpe, voiced=rmvpe
  F_f  flat@user_med, f0 来自 fastyin（训练同源）, voiced=fastyin
  G_r  flat@target_med, f0 rmvpe
  G_f  flat@target_med, f0 fastyin
用法: python diag3_flat_src.py <name>
"""
import sys, json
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

cfg_path = str(ENGINE / "configs/pitchdit_b1_eval.yaml")
ckpt = str(ENGINE / "runs/pitchdit_b2/best.pt")
cfg = load_cfg(cfg_path)

name = sys.argv[1]
BASE = Path("/data/nfs/xiaoyu/audio_test_11_out") / f"{name}__default"
WORK = BASE / "work"
OUT = Path("/data/nfs/xiaoyu/audio_edit/pitch_dit/tune_out_11/diag3") / name
OUT.mkdir(parents=True, exist_ok=True)

x, sr = sf.read(str(WORK / "target_input.wav"), dtype="float32", always_2d=True)
x = x.mean(1)
n100 = len(x) * 100 // SR
f0u_r = tp.rmvpe_100(WORK / "target_input.wav", dev)[:n100]
f0r_r = tp.rmvpe_100(WORK / "reference_input.wav", dev)
f0u_f, _ = mfm.extract_f0_conf(x, SR)
f0u_f = np.asarray(f0u_f[:n100], dtype=np.float32)
if len(f0u_f) < n100:
    f0u_f = np.concatenate([f0u_f, np.zeros(n100 - len(f0u_f), np.float32)])
xr, _ = sf.read(str(WORK / "reference_input.wav"), dtype="float32", always_2d=True)
f0r_f, _ = mfm.extract_f0_conf(xr.mean(1), SR)
f0r_f = np.asarray(f0r_f, dtype=np.float32)

am = np.load(WORK / "ts_map_refined.npy").astype(np.int64)
f0t = tp.map_ref_f0_to_user(f0r_r, am, n100, voiced_user=(f0u_r > 0))
k, st = tp.octave_adapt_k(f0u_r, f0t)
if k:
    f0t = f0t * (2.0 ** (-k))
f0t[f0u_r <= 0] = 0
med_user = float(np.median(f0u_r[f0u_r > 0]))
med_tgt = float(np.median(f0t[f0t > 0]))
print(f"k={k} med_user={med_user:.1f} med_tgt={med_tgt:.1f}", flush=True)


def flatten_world(f0_for_analysis, med_for_synth):
    """WORLD: 用 f0_for_analysis 分析 sp/ap, 以常数 med_for_synth 合成（voiced 掩码同分析）。"""
    x64 = x.astype(np.float64)
    hop = SR // 100
    _t, t = pw.dio(x64, SR, frame_period=hop / SR * 1000)
    n = min(len(t), len(f0_for_analysis))
    f0_w = np.zeros(len(t), dtype=np.float64)
    f0_w[:n] = f0_for_analysis[:n]
    sp = pw.cheaptrick(x64, f0_w, t, SR)
    ap = pw.d4c(x64, f0_w, t, SR)
    f0_flat = np.where(f0_w > 0, float(med_for_synth), 0.0)
    flat = pw.synthesize(f0_flat, sp, ap, SR, frame_period=hop / SR * 1000)
    return flat.astype(np.float32)[: len(x)]


variants = {
    "F_r": flatten_world(f0u_r, med_user),
    "F_f": flatten_world(f0u_f, med_user),
    "G_r": flatten_world(f0u_r, med_tgt),
    "G_f": flatten_world(f0u_f, med_tgt),
}

vae_fsq.VADIR = cfg["model"]["vae_dir"]
vae = vae_fsq.load_vae(device=dev, dtype="float32")
flats = {}
for key, fl_w in variants.items():
    with torch.no_grad():
        flats[key] = encode_long(vae, vae_fsq, fl_w.astype(np.float32))
del vae; torch.cuda.empty_cache()

pack, mask = tp.build_f0_pack(f0t, (f0t > 0).astype(np.float32))
model, _ = build_model(cfg_path, ckpt, dev)
lats = {}
for key in variants:
    T = min(len(flats[key]), len(pack), len(mask))
    lats[key] = tp.sample_windows(model, flats[key][:T], pack[:T], mask[:T], dev, steps=8, seed=0)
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
    res[key] = {"vs_target": tp.f0_stats(f0o[:n], f0t),
                "vs_user": tp.f0_stats(f0o[:n], f0u_r)}
    print(key, "vs_target", json.dumps(res[key]["vs_target"], ensure_ascii=False), flush=True)

(OUT / "diag3.json").write_text(json.dumps({"k": k, "oct": st, "med_user": med_user,
                                             "med_tgt": med_tgt, "res": res},
                                            indent=1, ensure_ascii=False))
print("WROTE", OUT / "diag3.json")
