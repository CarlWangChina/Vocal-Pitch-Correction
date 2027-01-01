#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""诊断5: 推理时 mask 来源与训练不一致（训练用 fastyin vflag，推理现在用 rmvpe voiced）。

训练: chunk_mask(25Hz) = fastyin conf>0 的 4:1 均值（这些歌 0.71-0.92），且
      f0_pack 也来自 fastyin。推理: mask 来自 rmvpe voiced（0.33-0.72）。
mask 又是 decoder 的 attention_mask → 大量帧被整帧屏蔽。

变体:
  V1 现状: mask=(f0_target>0), pack=f0_target
  V2 mask=(fastyin user voiced @25Hz), pack=f0_target(与原相同)
  V3 mask=fastyin, pack=ref_f0 映射到用户轴（不做 user-voiced gating）
  V4 mask=fastyin, pack=fastyin(user) 原旋律（对照：模型是否能仅靠 mask 变化改善）
用法: python diag5_mask.py <name> [gpu]
"""
import json, sys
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

name = sys.argv[1]
cfg_path = str(ENGINE / "configs/pitchdit_b1_eval.yaml")
ckpt = str(ENGINE / "runs/pitchdit_b2/best.pt")
cfg = load_cfg(cfg_path)

BASE = Path("/data/nfs/xiaoyu/audio_test_11_out") / f"{name}__default"
WORK = BASE / "work"
OUT = Path("/data/nfs/xiaoyu/audio_edit/pitch_dit/tune_out_11/diag5") / name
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

f0t_gated = tp.map_ref_f0_to_user(f0r_r, am, n100, voiced_user=(f0u_r > 0))
k, _ = tp.octave_adapt_k(f0u_r, f0t_gated)
if k:
    f0t_gated = f0t_gated * (2.0 ** (-k))
f0t_gated[f0u_r <= 0] = 0
f0t_free = tp.map_ref_f0_to_user(f0r_r, am, n100)
if k:
    f0t_free = f0t_free * (2.0 ** (-k))
med_tgt = float(np.median(f0t_gated[f0t_gated > 0]))

# flat 与主流程一致: fastyin 分析 + target 中位音域
flat, _ = tp.flatten_with_f0(x, f0u_f, med=med_tgt)
vae_fsq.VADIR = cfg["model"]["vae_dir"]
vae = vae_fsq.load_vae(device=dev, dtype="float32")
with torch.no_grad():
    flat_lat = encode_long(vae, vae_fsq, flat.astype(np.float32))
del vae; torch.cuda.empty_cache()

# fastyin voiced mask @25Hz（训练同源: 4:1 均值）
m100 = (f0u_f > 0).astype(np.float32)
if len(m100) % 4:
    m100 = np.concatenate([m100, np.zeros(4 - len(m100) % 4, np.float32)])
mask_fy = m100.reshape(-1, 4).mean(axis=1)

variants = {
    "V1_rmvpe_mask": (f0t_gated, None),
    "V2_fastyin_mask": (f0t_gated, mask_fy),
    "V3_fastyin_mask_freef0": (f0t_free, mask_fy),
    "V4_fastyin_pack_origf0": (f0u_f, mask_fy),
}

model, _ = build_model(cfg_path, ckpt, dev)
lats, packs = {}, {}
for key, (f0c, mask_override) in variants.items():
    pack, mask = tp.build_f0_pack(f0c, (f0c > 0).astype(np.float32))
    if mask_override is not None:
        mm = min(len(mask_override), len(mask))
        mask = mask.copy()
        mask[:mm] = mask_override[:mm]
    T = min(len(flat_lat), len(pack), len(mask))
    lats[key] = tp.sample_windows(model, flat_lat[:T], pack[:T], mask[:T], dev, steps=8, seed=0)
    packs[key] = f0c
    print("sampled", key, "mask_mean", round(float(mask[:T].mean()), 3), lats[key].shape, flush=True)
del model; torch.cuda.empty_cache()

vae = vae_fsq.load_vae(device=dev, dtype="float32")
res = {"k": int(k), "med_tgt": round(med_tgt, 1), "mask_rmvpe_mean": round(float((f0t_gated[:len(flat_lat)] > 0).mean()), 3),
       "mask_fastyin_mean": round(float(mask_fy[:len(flat_lat)].mean()), 3), "res": {}}
for key, f0c in packs.items():
    with torch.no_grad():
        w = vae_fsq.decode_chunked(torch.from_numpy(lats[key]), vae)
        w = vae_fsq.notch_filter(w, freqs=(250.0, 500.0))
    p = OUT / f"{key}.wav"
    sf.write(str(p), w.numpy().T.astype(np.float32), SR, subtype="FLOAT")
    f0o = tp.rmvpe_100(p, dev)
    n = min(len(f0o), len(f0t_gated))
    ms = (f0o[:n] > 0) & (f0t_gated[:n] > 0)
    lc = None
    if ms.sum() > 50:
        la = np.log2(f0o[:n][ms]); lb = np.log2(f0t_gated[:n][ms])
        lc = round(float(np.corrcoef(la, lb)[0, 1]), 3) if la.std() > 1e-6 else None
    res["res"][key] = {"vs_target": tp.f0_stats(f0o[:n], f0t_gated),
                       "vs_tgt_raw": tp.f0_stats(f0o[:n], f0t_gated * (2.0 ** k) if k else f0t_gated),
                       "vs_user": tp.f0_stats(f0o[:n], f0u_r),
                       "contour_corr_out_vs_target": lc}
    print(key, json.dumps(res["res"][key]["vs_target"], ensure_ascii=False), "corr", lc, flush=True)

(OUT / "diag5.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
print("WROTE", OUT / "diag5.json")
