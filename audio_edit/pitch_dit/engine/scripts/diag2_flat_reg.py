#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""诊断2: flat 的"拍平音域"应该取用户中位还是目标中位？

训练对 (ori, flat) 来自同一录音：flat 的常数 f0 = ori 的有声帧中位，
所以 flat 的 register 与 target f0 在同一音域。推理时 flat 用用户中位、
target f0 用参考旋律（可能高/低几个半音甚至八度）→ 模型见不到这种错配。

变体（同一首）:
  F flat@user_med  + f0_pack = target(k=1)        [当前 tune_pipeline]
  G flat@target_med + f0_pack = target(k=1)
  H flat@target_med + f0_pack = target(k=0 原始参考)
  I flat@user_med  + f0_pack = flat常数(无旋律)  [对照: 模型是否无视 f0]
"""
import sys, json
from pathlib import Path
import numpy as np
import torch
import soundfile as sf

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

name = sys.argv[1] if len(sys.argv) > 1 else "20261024_211521"
BASE = Path("/data/nfs/xiaoyu/audio_test_11_out") / f"{name}__default"
WORK = BASE / "work"
OUT = Path("/data/nfs/xiaoyu/audio_edit/pitch_dit/tune_out_11/diag2") / name
OUT.mkdir(parents=True, exist_ok=True)

x, sr = sf.read(str(WORK / "target_input.wav"), dtype="float32", always_2d=True)
x = x.mean(1)
n100 = len(x) * 100 // SR
f0u = tp.rmvpe_100(WORK / "target_input.wav", dev)[:n100]
f0r = tp.rmvpe_100(WORK / "reference_input.wav", dev)
am = np.load(WORK / "ts_map_refined.npy").astype(np.int64)
f0t_raw = tp.map_ref_f0_to_user(f0r, am, n100, voiced_user=(f0u > 0))
k, st = tp.octave_adapt_k(f0u, f0t_raw)
f0t_k = f0t_raw * (2.0 ** (-k)) if k else f0t_raw.copy()
f0t_k[f0u <= 0] = 0

med_user = float(np.median(f0u[f0u > 0]))
med_tgt = float(np.median(f0t_k[f0t_k > 0]))
print(f"k={k} med_user={med_user:.1f} med_target={med_tgt:.1f}", flush=True)

def flatten_at(f0_user, med):
    """用 f0_user 做 WORLD 分析（保持 sp/ap 正确），再以常数 f0=med 合成拍平音频。"""
    import pyworld as pw
    x64 = x.astype(np.float64)
    hop = SR // 100
    _t, t = pw.dio(x64, SR, frame_period=hop / SR * 1000)
    n = min(len(t), len(f0_user))
    f0_w = np.zeros(len(t), dtype=np.float64)
    f0_w[:n] = f0_user[:n]
    sp = pw.cheaptrick(x64, f0_w, t, SR)
    ap = pw.d4c(x64, f0_w, t, SR)
    f0_flat = np.where(f0_w > 0, float(med), 0.0)
    flat = pw.synthesize(f0_flat, sp, ap, SR, frame_period=hop / SR * 1000)
    return flat.astype(np.float32)[: len(x)]

variants = {
    "F_user_med": (flatten_at(f0u, med_user), f0t_k),
    "G_tgt_med": (flatten_at(f0u, med_tgt), f0t_k),
    "H_tgt_med_k0": (flatten_at(f0u, med_tgt), f0t_raw),
    "I_user_med_constf0": (flatten_at(f0u, med_user), np.where(f0u > 0, med_user, 0.0).astype(np.float32)),
    "J_user_med_flatpack": (flatten_at(f0u, med_user),
                            tp.map_ref_f0_to_user(f0r, am, n100, voiced_user=(f0u > 0))),
}
# J 只是 k=0 且 flat@user，跟 A 一样；保留占位。

vae_fsq.VADIR = cfg["model"]["vae_dir"]
vae = vae_fsq.load_vae(device=dev, dtype="float32")
flats = {}
for key, (fl_w, _) in variants.items():
    with torch.no_grad():
        flats[key] = encode_long(vae, vae_fsq, fl_w.astype(np.float32))
del vae; torch.cuda.empty_cache()

model, _ = build_model(cfg_path, ckpt, dev)
lats = {}
for key, (fl_w, f0c) in variants.items():
    pack, mask = tp.build_f0_pack(f0c, (f0c > 0).astype(np.float32))
    T = min(len(flats[key]), len(pack), len(mask))
    lats[key] = tp.sample_windows(model, flats[key][:T], pack[:T], mask[:T], dev, steps=8, seed=0)
    print("sampled", key, lats[key].shape, flush=True)
del model; torch.cuda.empty_cache()

vae = vae_fsq.load_vae(device=dev, dtype="float32")
res = {}
for key, (fl_w, f0c) in variants.items():
    with torch.no_grad():
        w = vae_fsq.decode_chunked(torch.from_numpy(lats[key]), vae)
        w = vae_fsq.notch_filter(w, freqs=(250.0, 500.0))
    p = OUT / f"{key}.wav"
    sf.write(str(p), w.numpy().T.astype(np.float32), SR, subtype="FLOAT")
    f0o = tp.rmvpe_100(p, dev)
    n = min(len(f0o), len(f0t_k))
    res[key] = {"vs_target_k": tp.f0_stats(f0o[:n], f0t_k),
                "vs_target_raw": tp.f0_stats(f0o[:n], f0t_raw),
                "vs_user": tp.f0_stats(f0o[:n], f0u),
                "voiced_out": round(float((f0o > 0).mean()), 3)}
    print(key, "vs_target_k", json.dumps(res[key]["vs_target_k"], ensure_ascii=False), flush=True)
    print("   vs_user", json.dumps(res[key]["vs_user"], ensure_ascii=False), flush=True)

(OUT / "diag2.json").write_text(json.dumps({"k": k, "oct": st,
                                             "med_user": med_user, "med_tgt": med_tgt,
                                             "res": res}, indent=1, ensure_ascii=False))
print("WROTE", OUT / "diag2.json")
