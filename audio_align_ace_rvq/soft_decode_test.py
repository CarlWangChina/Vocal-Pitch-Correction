#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""同一份 logits, 三种读出方式的对比 —— 判断 0.715 的余弦是"模型不知道"还是"argmax 丢了"。

背景: 用 argmax 硬选 16 x 2048 里的一个码, 模型输出 latent 的能量是目标的 1.7 倍。
这既可能因为模型本身偏了, 也可能因为硬选在挑极端码字。三种读出:
    hard   每层 argmax 码字(codes -> dequant), 就是 generate() 现在的行为
    soft   每层用整个分布做期望: lat = sum_q (P_q @ cb[q]) —— 保能量, 但只是在码字凸包里
    proj   soft 之后再 rvq_encode 投影回码本 —— 在流形上(治 drone 的前提不能丢)
外加两种刻度对齐(乘 1/sqrt(energy_ratio))。

用 forward hook 抓 rvq_heads 的 logits, 不改 model.py。

用法: python soft_decode_test.py --ckpt ... --gpu 0
"""
from __future__ import annotations

import os
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "audio_align_ace"))
sys.path.insert(0, str(_HERE))            # rvq 目录必须在最前: 两个目录都有 dataset.py / model.py

from ablate_rvq_layers import write_wav  # noqa: E402  (它模块级会往 sys.path 插 ace 目录)
sys.path.insert(0, str(_HERE))            # 所以导入它之后必须重新置顶

from dataset import build_feature, load_npz  # noqa: E402
from model import RvqAlignConfig, RvqAlignModel  # noqa: E402
from rvq_codebook import load_codebook, rvq_encode  # noqa: E402
from vae_fsq import SR, decode_chunked, load_vae  # noqa: E402

# 两个目录有同名模块, 解析错了不一定报错但行为不同(dataset 两边都有 build_feature) —— 显式断言
import dataset as _ds  # noqa: E402
import model as _md  # noqa: E402

assert "ace_rvq" in _ds.__file__ and "ace_rvq" in _md.__file__, \
    f"同名模块解析错: dataset={_ds.__file__} model={_md.__file__}"

# 用户已用耳朵标定过的锚点: cos(keep_c, keep16) -> 听感
ANCHOR = {1: 0.709, 3: 0.819, 9: 0.936, 16: 1.0}


def cos(a, b):
    return float(torch.nn.functional.cosine_similarity(
        a.double().flatten(), b.double().flatten(), dim=0))


def snr_db(x, y):
    return float(10 * np.log10(x.double().pow(2).sum() /
                               max((x.double() - y.double()).pow(2).sum(), 1e-12)))


def run_one(model, cb, ts_d, ot_d, ori_d, device, max_frames, vae=None, wav_dir=None):
    Q = cb.shape[0]
    # T 的定义与 train.infer_test_samples 完全一致, 保证与已存的 _codes.npy 可比
    T = min(len(ts_d["ppg"]) // 2, len(ot_d["ppg"]) // 2,
            ts_d["rvq_codes"].shape[1], ot_d["rvq_codes"].shape[1],
            ori_d["rvq_codes"].shape[1], max_frames)
    ts = np.asarray(ts_d["rvq_codes"])[:, :T]
    ot = np.asarray(ot_d["rvq_codes"])[:, :T]
    true = np.asarray(ori_d["rvq_codes"])[:, :T]

    feat_ts = torch.from_numpy(build_feature(ts_d, T)).float().unsqueeze(0).to(device)
    feat_ot = torch.from_numpy(build_feature(ot_d, T)).float().unsqueeze(0).to(device)

    probs = [[] for _ in range(Q)]

    def mk(i):
        def hook(_m, _inp, out):
            # out 就是 Linear 的输出 (1,V); 别再切 [0], 那会切掉 batch 维
            probs[i].append(torch.softmax(out.float(), dim=-1).cpu())
        return hook

    hs = [h.register_forward_hook(mk(i)) for i, h in enumerate(model.rvq_heads)]
    try:
        with torch.no_grad():
            codes, _f0, lat_hard = model.generate(
                feat_ts, feat_ot,
                torch.from_numpy(ts.T).long().unsqueeze(0).to(device),
                torch.from_numpy(ot.T).long().unsqueeze(0).to(device))
    finally:
        for h in hs:
            h.remove()

    P = torch.stack([torch.cat(probs[q], dim=0) for q in range(Q)])      # (Q,T,V)
    assert P.shape[1] == T, f"prob 帧数 {P.shape[1]} != {T}"
    lat_true = sum(cb[q][torch.as_tensor(true[q]).long()] for q in range(Q)).cpu()
    lat_hard = lat_hard[0].cpu().float()
    lat_soft = sum(P[q] @ cb[q].cpu().float() for q in range(Q))          # (T,64)
    codes_proj = rvq_encode(lat_soft.to(device).float(), cb)
    lat_proj = sum(cb[q][torch.as_tensor(np.asarray(codes_proj)[q]).long()]
                   for q in range(Q)).cpu().float()

    out = {}
    for name, lat in (("hard", lat_hard), ("soft", lat_soft), ("proj", lat_proj)):
        g = float(lat.double().pow(2).sum() / lat_true.double().pow(2).sum())
        out[name] = dict(cos=cos(lat, lat_true), snr=snr_db(lat_true, lat),
                         gain=g, snr_fix=snr_db(lat_true, lat / np.sqrt(g)))
    # 各层平均最大概率(模型有多确定) + 软读出后与真值的逐层能量比
    out["_conf"] = float(P.max(dim=-1).values.mean())
    out["_ent"] = float(-(P.clamp_min(1e-9).log() * P).sum(-1).mean())
    return out, Q, {"true": lat_true, "hard": lat_hard, "soft": lat_soft, "proj": lat_proj}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--cache-dir", default=str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/data/cache")
    p.add_argument("--ids", default="181950,200070,202501,203030,188067,197644,201297,203150")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--max-frames", type=int, default=750)
    p.add_argument("--save-lat", default="", help="存三种读出的 latent 到这个目录(给 listen_model.py 出 wav)")
    p.add_argument("--save-wav", default="",
                   help="每种读出都 VAE 解码成 wav, 拼成 {sid}_READOUTS.wav: keep16 -> hard -> soft -> proj")
    args = p.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    mc = cfg["model"]
    model_cfg = RvqAlignConfig(
        d_model=mc["d_model"], n_head=mc["n_head"], n_enc_layers=mc["n_enc_layers"],
        n_dec_layers=mc["n_dec_layers"], d_ff=mc["d_ff"], dropout=mc["dropout"],
        ppg_dim=mc["ppg_dim"], vec_dim=mc["vec_dim"], mel_dim=mc["mel_dim"],
        latent_dim=mc["latent_dim"], num_quantizers=mc["num_quantizers"],
        codebook_size=mc["codebook_size"], f0_bins=mc["f0_bins"],
        rope_base=mc["rope_base"], max_seq_len=mc["max_seq_len"],
        rvq_codebook_path=mc["rvq_codebook_path"])
    device = f"cuda:{args.gpu}"
    model = RvqAlignModel(model_cfg).to(device)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"加载 {args.ckpt} (step {ck.get('step')})")
    cb = load_codebook(mc["rvq_codebook_path"], device=device)
    vae = load_vae(device=device, dtype="float32") if args.save_wav else None
    CD = Path(args.cache_dir)

    print(f"\n{'id':>8} | {'读出':>5} {'余弦':>7} {'等价 keep_c':>10} {'能量比':>7} "
          f"{'latSNR':>7} {'对齐后':>7}")
    print("-" * 74)
    agg = {}
    for sid in [s.strip() for s in args.ids.split(",") if s.strip()]:
        try:
            ts_d = load_npz(CD, "timeshift", sid)
            ot_d = load_npz(CD, "outtune", sid)
            ori_d = load_npz(CD, "ori", sid)
            out, Q, lats = run_one(model, cb, ts_d, ot_d, ori_d, device, args.max_frames)
        except Exception as e:  # noqa: BLE001
            print(f"{sid:>8} | 失败: {e}")
            continue
        if args.save_lat:
            d = Path(args.save_lat)
            d.mkdir(parents=True, exist_ok=True)
            for nm, lt in lats.items():
                np.save(d / f"{sid}_lat_{nm}.npy", lt.numpy().astype(np.float32))
        if args.save_wav:
            # keep16(天花板) -> hard(旧 argmax) -> soft(期望) -> proj(期望+投影回码本)
            d = Path(args.save_wav)
            d.mkdir(parents=True, exist_ok=True)
            seq = []
            for nm in ("true", "hard", "soft", "proj"):
                w = decode_chunked(lats[nm].to(device).float(), vae, torch.float32)
                seq += [w, torch.zeros(2, int(0.5 * SR))]
            write_wav(d / f"{sid}_READOUTS.wav", torch.cat(seq, dim=1))
            print(f"{'':>8} | 已写 {sid}_READOUTS.wav (keep16 -> hard -> soft -> proj)")
        for name in ("hard", "soft", "proj"):
            d = out[name]
            equiv = min(ANCHOR, key=lambda c: abs(ANCHOR[c] - d["cos"]))
            tag = f"keep{equiv:02d}" + ("(打电话)" if equiv == 3 else
                                        "(完美复刻)" if equiv == 9 else "")
            print(f"{sid:>8} | {name:>5} {d['cos']:>7.3f} {tag:>10} "
                  f"{d['gain']:>7.3f} {d['snr']:>6.2f}d {d['snr_fix']:>6.2f}d")
            agg.setdefault(name, []).append((d["cos"], d["snr"], d["snr_fix"], d["gain"]))
        print(f"{'':>8} | 平均最大概率 {out['_conf']:.3f}, 分布熵 {out['_ent']:.3f} "
              f"(满=ln2048={np.log(2048):.2f})")
    print("-" * 74)
    for name, v in agg.items():
        a = np.mean(v, axis=0)
        print(f"  {name:>5} 平均: 余弦 {a[0]:.3f} | latSNR {a[1]:.2f}dB | "
              f"对齐后 {a[2]:.2f}dB | 能量比 {a[3]:.3f}")


if __name__ == "__main__":
    main()
