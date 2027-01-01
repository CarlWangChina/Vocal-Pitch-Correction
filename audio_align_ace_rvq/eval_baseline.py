#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""eval_baseline.py — 用 enhance_timbre 自己的数据/度量, 大样本判定目标方向。

问的是同一个量: gap = cos(e_ori, e_pos) - cos(e_ori, e_neg) 在训练窗上有多大/多稳。
小样本(n=8)会给出相反的符号, 所以这里取 n=300 个随机训练窗, 并分别报 30s / 10s 两种
目标长度(脚本默认 10s = timbre_span_frames/25), 看清长度对结论的影响。

跑在 acestep env: CUDA_VISIBLE_DEVICES=0 python eval_baseline.py
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/audio_align_ace")
sys.path.insert(0, str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/samoye")
sys.path.insert(0, str(HERE))

import enhance_timbre as E  # noqa: E402

DEV = "cuda:0"
N = 300


def run(n_samples, span_frames, train_ids, ds_kw, spk_enc, tag):
    ds = E.EnhanceDataset(train_ids, is_train=True, seed=123, **ds_kw)
    gaps, cp, cn, cpn, n = [], [], [], [], 0
    for i in range(n_samples):
        b = ds[i]
        if b["mel_pos"] is None or b["mel_neg"] is None or b["mel_ori"] is None:
            continue
        eo = E.spk_embed(b["mel_pos"].to(DEV), spk_enc, grad=False)
        et = E.spk_embed(b["mel_neg"].to(DEV), spk_enc, grad=False)
        er = E.spk_embed(b["mel_ori"].to(DEV), spk_enc, grad=False)
        a, b_, c = float(E.cos(er, eo)), float(E.cos(er, et)), float(E.cos(eo, et))
        cp.append(a); cn.append(b_); cpn.append(c); gaps.append(a - b_)
        n += 1
    g = np.asarray(gaps)
    pos = int((g > 0).sum())
    nz = len(g)
    z = (pos - nz / 2) / np.sqrt(nz / 4) if nz else 0.0
    print(f"\n===== {tag} (目标长度 {span_frames/25:.0f}s) n={n} =====")
    print(f"cos(ori,pos)  = {np.mean(cp):.4f} ± {np.std(cp):.4f}")
    print(f"cos(ori,neg)  = {np.mean(cn):.4f} ± {np.std(cn):.4f}")
    print(f"cos(pos,neg)  = {np.mean(cpn):.4f} ± {np.std(cpn):.4f}")
    print(f"gap=cos(ori,pos)-cos(ori,neg): 均值 {g.mean():+.4f} 中位 {np.median(g):+.4f} "
          f"标准差 {g.std():.4f}")
    print(f"gap>0 占比 {pos}/{nz} = {pos/nz:.1%}  |  符号检验 z={z:+.2f}")
    return {"n": n, "gap_mean": float(g.mean()), "gap_frac": pos / nz, "z": float(z)}


def main():
    with open(HERE / "config_phase3.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    root = Path(cfg["root"])
    cache_dir = Path(cfg["cache_dir"])
    dc = cfg["data"]
    chunk_frames = int(round(dc["chunk_s"] * dc["model_rate"]))
    basis = torch.from_numpy(np.load(HERE / "spk_mel_basis.npy").astype(np.float32))
    spk_enc = E.load_spk_encoder(
        HERE.parent / "samoye" / "speaker_pretrain" / "best_model.pth.tar", DEV)

    train_ids, _ = E.load_ids(cfg["id_list"], dc["val_fraction"], 0)
    pos_dir = root / "data" / "audio_outtune"
    neg_dir = root / "data" / "audio_timeshift"
    ori_dir = root / "data" / "audio_ori"

    base = dict(cache_dir=cache_dir, chunk_frames=chunk_frames, mel_basis=basis,
                pos_dir=pos_dir, neg_dir=neg_dir, ori_dir=ori_dir,
                ot_route=dc.get("ot_route", "outtune"), ffmpeg="ffmpeg")

    res = {}
    for span_frames, tag in ((750, "整窗 30s 目标(与输出不同长)"),
                             (250, "尾部 10s 目标(脚本默认, 与输出同长)")):
        kw = dict(base, timbre_span_sec=span_frames / dc["model_rate"])
        res[tag] = run(N, span_frames, train_ids, kw, spk_enc, tag)
    print("\n参考: probe5 在 30s 窗上测得 gap 均值 -0.0120 / gap>0 22.5% (n=120)")
    for k, v in res.items():
        print(f"  {k}: gap均值 {v['gap_mean']:+.4f}, gap>0 {v['gap_frac']:.1%}, z={v['z']:+.2f}")


if __name__ == "__main__":
    main()
