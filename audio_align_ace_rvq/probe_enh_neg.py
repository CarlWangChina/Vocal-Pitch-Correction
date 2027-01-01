#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""probe_enh_neg.py — 在 phase4 的新数据上, 实测「音色轴」到底成不成立。

对同一批训练窗, 用 enhance_timbre 自己的 spk encoder 度量:
    gap = cos(e_ori, e_pos) - cos(e_ori, e_neg)
pos 固定 = data/audio_outtune(跑调, 同歌手)。neg 分别取两个候选:
    (a) data/audio_timeshift      旧 ts 槽: 同歌手, 只做时间拉伸/压缩
    (b) data/audio_timeshift_svc  新 ts 槽: 时间偏移 + **换成别人的音色**

判据: gap 均值 > 0 且 gap>0 占比明显 > 50% => 这条音色轴在数据上成立, loss 方向不打架。
(a) 在 phase3 的 md5 数据上实测是负的(-0.0086, gap>0 26%), 是旧 README 警告的根因;
本次要确认换成 svc 后是否转正。

跑在 acestep env: CUDA_VISIBLE_DEVICES=0 python probe_enh_neg.py --n 300
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import enhance_timbre as E  # noqa: E402

DEV = "cuda:0"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "config_phase4.yaml"))
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--span-frames", type=int, default=250)
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    root = Path(cfg["root"])
    cache_dir = Path(cfg["cache_dir"])
    dc, mc = cfg["data"], cfg["model"]
    chunk_frames = int(round(dc["chunk_s"] * dc["model_rate"]))
    span_sec = args.span_frames / dc["model_rate"]

    basis = torch.from_numpy(np.load(HERE / "spk_mel_basis.npy").astype(np.float32))
    spk_enc = E.load_spk_encoder(
        HERE.parent / "samoye" / "speaker_pretrain" / "best_model.pth.tar", DEV)

    ids = [l.strip() for l in Path(cfg["id_list"]).read_text().split() if l.strip()]
    rng = np.random.RandomState(args.seed)
    probe_ids = list(rng.choice(ids, size=min(args.n, len(ids)), replace=False))
    print(f"id_list={cfg['id_list']} 共 {len(ids)}, 抽样 {len(probe_ids)}")

    pos_dir = root / "data" / "audio_outtune"
    ori_dir = root / "data" / "audio_ori_old"

    negs = {
        "timeshift(旧: 同歌手拉伸)": root / "data" / "audio_timeshift",
        "timeshift_svc(新: 换音色)": root / "data" / "audio_timeshift_svc",
    }
    ts_route = dc.get("ts_route", "timeshift")
    ds_kw = dict(cache_dir=cache_dir, chunk_frames=chunk_frames, mel_basis=basis,
                 pos_dir=pos_dir, ori_dir=ori_dir, ot_route=dc.get("ot_route", "outtune"),
                 ts_route=ts_route, timbre_span_sec=span_sec, is_train=False, seed=args.seed)

    for tag, neg_dir in negs.items():
        ds = E.EnhanceDataset(probe_ids, neg_dir=neg_dir, **ds_kw)
        cp, cn, co, gaps = [], [], [], []
        for i in range(len(ds)):
            try:
                b = ds[i]
            except Exception as e:                                   # noqa: BLE001
                continue
            if b["mel_pos"] is None or b["mel_neg"] is None or b["mel_ori"] is None:
                continue
            eo = E.spk_embed(b["mel_pos"].to(DEV), spk_enc, grad=False)
            en = E.spk_embed(b["mel_neg"].to(DEV), spk_enc, grad=False)
            er = E.spk_embed(b["mel_ori"].to(DEV), spk_enc, grad=False)
            a, b_, c = float(E.cos(er, eo)), float(E.cos(er, en)), float(E.cos(eo, en))
            cp.append(a); cn.append(b_); co.append(c); gaps.append(a - b_)
        g = np.asarray(gaps)
        if len(g) == 0:
            print(f"\n===== neg = {tag}: 无有效样本 =====")
            continue
        pos_frac = float((g > 0).mean())
        z = (pos_frac * len(g) - len(g) / 2) / np.sqrt(len(g) / 4)
        print(f"\n===== neg = {tag} (span {span_sec:.0f}s, n={len(g)}) =====")
        print(f"  cos(ori,pos)  = {np.mean(cp):.4f} ± {np.std(cp):.4f}")
        print(f"  cos(ori,neg)  = {np.mean(cn):.4f} ± {np.std(cn):.4f}")
        print(f"  cos(pos,neg)  = {np.mean(co):.4f} ± {np.std(co):.4f}")
        print(f"  gap = {g.mean():+.4f} (中位 {np.median(g):+.4f}, 标准差 {g.std():.4f})")
        print(f"  gap>0 占比 {int((g>0).sum())}/{len(g)} = {pos_frac:.1%}   符号检验 z={z:+.2f}")


if __name__ == "__main__":
    main()
