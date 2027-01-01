#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""verify_enhance_delta.py — 独立对照: base(热启动源) vs enhanced(增强后) 在**同一批
held-out 窗口**上的音色指标与对齐指标。

为什么要独立做: 训练日志里的 eval 是训练中自评(同进程、模型在变), 不能当结论。这里
两个模型在完全相同的 pack 上各跑一遍, 数字可直接相减。

指标:
  cos(out,pos) / cos(out,neg) / gap   —— 音色目标(越大越好, gap 越大越"贴 pos 远 neg")
  ce  —— RVQ 逐头加权 CE 的均值(对齐能力; 增强不应把它推坏)
  acc —— 逐头 argmax 命中率均值

held-out: 用 seed=777 从 ids.txt 抽 --n 个, 与训练 split(seed=0) 不同。

跑在 acestep env: CUDA_VISIBLE_DEVICES=0 python verify_enhance_delta.py --n 200
"""
import os
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import enhance_timbre as E  # noqa: E402


@torch.no_grad()
def eval_model(model, loader, vae, spk_enc, basis_dev, span_frames, layer_w, device):
    model.eval()
    rows = []
    for pack in loader:
        h = model._hidden(pack["feat_ts"].to(device), pack["feat_ot"].to(device),
                          pack["codes_ts"].to(device), pack["codes_ot"].to(device),
                          pack["codes_ori"].to(device), pack["f0_bins_ori"].to(device))
        ce, acc, _accs, _l2, lat_exp = E.heads_forward(
            model, h, pack["codes_ori"].to(device), pack["mask"].to(device), layer_w, 0.0)
        for i in range(pack["feat_ts"].shape[0]):
            if pack["mel_pos"][i] is None or pack["mel_neg"][i] is None:
                continue
            span = lat_exp[i][-span_frames:]
            e_out = E.timbre_from_latent_span(vae, spk_enc, span, basis_dev, grad=False)
            e_pos = E.spk_embed(pack["mel_pos"][i].to(device), spk_enc, grad=False)
            e_neg = E.spk_embed(pack["mel_neg"][i].to(device), spk_enc, grad=False)
            rows.append((pack["sid"][0], float(E.cos(e_out, e_pos)),
                         float(E.cos(e_out, e_neg)), float(ce.detach()), float(acc)))
    return rows


def summarize(name, rows):
    cp = np.array([r[1] for r in rows]); cn = np.array([r[2] for r in rows])
    ce = np.array([r[3] for r in rows]); ac = np.array([r[4] for r in rows])
    g = cp - cn
    print(f"\n===== {name} (n={len(rows)}) =====")
    print(f"  cos(out,pos) = {cp.mean():.4f} ± {cp.std():.4f}")
    print(f"  cos(out,neg) = {cn.mean():.4f} ± {cn.std():.4f}")
    print(f"  gap          = {g.mean():+.4f} ± {g.std():.4f}   (gap>0 占比 {(g>0).mean():.1%})")
    print(f"  对齐: ce = {ce.mean():.4f}  acc = {ac.mean():.4f}")
    return {"n": len(rows), "cos_pos": cp, "cos_neg": cn, "gap": g, "ce": ce, "acc": ac}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "config_phase4.yaml"))
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--span-frames", type=int, default=250)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--base", default=str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/models/"
                                      "audio_align_ace_rvq/ckpts_phase3/latest.pt")
    ap.add_argument("--enh", default=str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/models/"
                                     "audio_align_ace_rvq/ckpts_enhance/latest.pt")
    ap.add_argument("--enh-ddp", default=str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/models/"
                                         "audio_align_ace_rvq/ckpts_enhance_ddp/latest.pt",
                    help="8卡 DDP 版产物; 传空串跳过该对照")
    ap.add_argument("--pos-dir", default="data/audio_outtune")
    ap.add_argument("--neg-dir", default="data/audio_timeshift_svc")
    ap.add_argument("--ori-dir", default="data/audio_ori_old")
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()
    device = f"cuda:{args.gpu}"

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    root = Path(cfg["root"]); cache_dir = Path(cfg["cache_dir"])
    dc, mc, tr = cfg["data"], cfg["model"], cfg["train"]
    chunk_frames = int(round(dc["chunk_s"] * dc["model_rate"]))
    span_sec = args.span_frames / dc["model_rate"]

    basis = torch.from_numpy(np.load(HERE / "spk_mel_basis.npy").astype(np.float32))
    basis_dev = basis.to(device)
    spk_enc = E.load_spk_encoder(
        HERE.parent / "samoye" / "speaker_pretrain" / "best_model.pth.tar", device)
    vae = E.load_vae(device=device, dtype="float32")
    for q in vae.parameters():
        q.requires_grad_(False)

    hw = tr.get("rvq_head_weights")
    layer_w = None
    if hw:
        s = sum(float(x) for x in hw)
        layer_w = [float(x) * len(hw) / s for x in hw]

    ids = [l.strip() for l in Path(cfg["id_list"]).read_text().split() if l.strip()]
    rng = np.random.RandomState(args.seed)
    sel = list(rng.choice(ids, size=min(args.n, len(ids)), replace=False))
    ds = E.EnhanceDataset(sel, cache_dir=cache_dir, chunk_frames=chunk_frames,
                          mel_basis=basis, pos_dir=root / args.pos_dir,
                          neg_dir=root / args.neg_dir, ori_dir=root / args.ori_dir,
                          ot_route=dc.get("ot_route", "outtune"),
                          ts_route=dc.get("ts_route", "timeshift"),
                          timbre_span_sec=span_sec, is_train=False, seed=args.seed)
    print(f"held-out: seed={args.seed}, 从 {len(ids)} 抽 {len(sel)}; span={span_sec:.0f}s")

    out = {}
    models = [("base(phase3 latest)", args.base),
              ("enhanced(ckpts_enhance)", args.enh)]
    if args.enh_ddp:
        models.append(("enhanced_ddp(ckpts_enhance_ddp)", args.enh_ddp))
    for tag, ckpt in models:
        model = E.RvqAlignModel(E.RvqAlignConfig(
            d_model=mc["d_model"], n_head=mc["n_head"], n_enc_layers=mc["n_enc_layers"],
            n_dec_layers=mc["n_dec_layers"], d_ff=mc["d_ff"], dropout=mc["dropout"],
            ppg_dim=mc["ppg_dim"], vec_dim=mc["vec_dim"], mel_dim=mc["mel_dim"],
            latent_dim=mc["latent_dim"], num_quantizers=mc["num_quantizers"],
            codebook_size=mc["codebook_size"], f0_bins=mc["f0_bins"],
            rope_base=mc["rope_base"], max_seq_len=mc["max_seq_len"],
            rvq_codebook_path=mc["rvq_codebook_path"])).to(device)
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        print(f"\n载入 {tag}: {ckpt} (step {ck.get('step')})")
        # 逐样本(不经 collate), 保证两个模型拿到完全相同的窗口
        rows = []
        for i in range(len(sel)):
            sid = ds.ids[i]
            try:
                b = ds[i]
            except Exception as e:                                    # noqa: BLE001
                print(f"  跳过 {sid}: {e}")
                continue
            if b["mel_pos"] is None or b["mel_neg"] is None:
                continue
            pack = E.collate_enhance([b])
            rows += eval_model(model, [pack], vae, spk_enc, basis_dev,
                               args.span_frames, layer_w, device)
            if (i + 1) % 50 == 0:
                print(f"  ...{i+1}/{len(sel)}")
        out[tag] = summarize(tag, rows)
        del model
        torch.cuda.empty_cache()

    ks = list(out)
    if len(ks) >= 2:
        a = out[ks[0]]
        print("\n===== 差值 (相对 base) =====")
        for k in ks[1:]:
            b = out[k]
            print(f"  [{k}]")
            print(f"    Δcos(out,pos) = {b['cos_pos'].mean()-a['cos_pos'].mean():+.4f}")
            print(f"    Δcos(out,neg) = {b['cos_neg'].mean()-a['cos_neg'].mean():+.4f}")
            print(f"    Δgap          = {b['gap'].mean()-a['gap'].mean():+.4f}")
            print(f"    Δce           = {b['ce'].mean()-a['ce'].mean():+.4f}  (正=对齐变差)")
            print(f"    Δacc          = {b['acc'].mean()-a['acc'].mean():+.4f}")


if __name__ == "__main__":
    main()
