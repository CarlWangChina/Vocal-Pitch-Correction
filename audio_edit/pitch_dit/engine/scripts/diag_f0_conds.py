#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""诊断: 同一首 20261024_211521，不同 f0 条件下 pitch_dit 输出 vs 目标的 f0 误差。

测 5 组:
  A rmvpe_target          (tune_pipeline 现状)
  B rmvpe_target * 2      (看输出是否跟随 +1 oct)
  C rmvpe_target / 2
  D fastyin(用户原声)      (训练同源 f0)
  E fastyin(参考原声)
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

WORK = Path("/data/nfs/xiaoyu/audio_test_11_out/20261024_211521__default/work")
OUT = Path("/data/nfs/xiaoyu/audio_edit/pitch_dit/tune_out_11/diag")
OUT.mkdir(parents=True, exist_ok=True)
SR = 48000
dev = "cuda:0"
torch.cuda.set_device(0)

import tune_pipeline as tp
import vae_fsq
from preencode_song import encode_long
from eval_audio import build_model, load_cfg

cfg_path = str(ENGINE / "configs/pitchdit_b1_eval.yaml")
ckpt = str(ENGINE / "runs/pitchdit_b2/best.pt")
cfg = load_cfg(cfg_path)

x, sr = sf.read(str(WORK / "target_input.wav"), dtype="float32", always_2d=True)
x = x.mean(1)
n100 = len(x) * 100 // SR
f0u = tp.rmvpe_100(WORK / "target_input.wav", dev)[:n100]
f0r = tp.rmvpe_100(WORK / "reference_input.wav", dev)
am = np.load(WORK / "ts_map_refined.npy").astype(np.int64)
f0t = tp.map_ref_f0_to_user(f0r, am, n100, voiced_user=(f0u > 0))

# 训练同源 fastyin
import make_flat_mel as mfm
f0u_fy, cfu = mfm.extract_f0_conf(x, SR)
f0r_w, _ = sf.read(str(WORK / "reference_input.wav"), dtype="float32", always_2d=True)
f0r_fy, cfr = mfm.extract_f0_conf(f0r_w.mean(1), SR)
f0t_fy = tp.map_ref_f0_to_user(f0r_fy, am, min(len(f0u_fy), n100), voiced_user=(f0u_fy[:min(len(f0u_fy), n100)] > 0))

print("len", len(x), n100, "rmvpe voiced", (f0u > 0).mean(), "fastyin voiced", (f0u_fy > 0).mean())
print("rmvpe med", np.median(f0u[f0u > 0]), "fastyin med", np.median(f0u_fy[f0u_fy > 0]))
print("target med", np.median(f0t[f0t > 0]), "target_fy med", np.median(f0t_fy[f0t_fy > 0]))

# flat: 用训练同源 fastyin 拍平（与训练一致）
flat_fy, med = mfm.flatten(x, SR, f0u_fy)
vae_fsq.VADIR = cfg["model"]["vae_dir"]
vae = vae_fsq.load_vae(device=dev, dtype="float32")
with torch.no_grad():
    flat_lat = encode_long(vae, vae_fsq, flat_fy.astype(np.float32))
del vae; torch.cuda.empty_cache()

conds = {
    "A_rmvpe_target": f0t,
    "B_rmvpe_target_x2": f0t * 2.0,
    "C_rmvpe_target_d2": f0t / 2.0,
    "D_fastyin_user": f0u_fy[:n100],
    "E_fastyin_target": f0t_fy,
}

model, _ = build_model(cfg_path, ckpt, dev)
lats = {}
for k, f0 in conds.items():
    pack, mask = tp.build_f0_pack(f0, (f0 > 0).astype(np.float32))
    T = min(len(flat_lat), len(pack), len(mask))
    lats[k] = tp.sample_windows(model, flat_lat[:T], pack[:T], mask[:T], dev, steps=8, seed=0)
    print("sampled", k, lats[k].shape, flush=True)
del model; torch.cuda.empty_cache()

vae = vae_fsq.load_vae(device=dev, dtype="float32")
res = {}
for k, lat in lats.items():
    with torch.no_grad():
        w = vae_fsq.decode_chunked(torch.from_numpy(lat), vae)
        w = vae_fsq.notch_filter(w, freqs=(250.0, 500.0))
    p = OUT / f"{k}.wav"
    sf.write(str(p), w.numpy().T.astype(np.float32), SR, subtype="FLOAT")
    f0o = tp.rmvpe_100(p, dev)
    n = min(len(f0o), len(conds[k]))
    res[k] = {"vs_cond": tp.f0_stats(f0o[:n], conds[k]),
              "vs_user_rmvpe": tp.f0_stats(f0o[:n], f0u)}
    print(k, json.dumps(res[k]["vs_cond"]), flush=True)

(OUT / "diag_conds.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
