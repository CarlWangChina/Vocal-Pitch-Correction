#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""评测 test_output/audio_align_ace_rvq 下各 step 的推理输出。

infer_test_samples(训练中每 eval_every=1000 步自动跑)往 <root>/<step>/ 写
{sid}_codes.npy / {sid}_f0_bins.npy / _lat.npy。本脚本**不加载模型** —— 只用这些落盘
产物 + cache 里的真值码/f0, 评出四类数:
  1. 码:   逐层准确率(自回归推理路径) + 全 16 层命中
  2. latent: SNR / 余弦 / 能量比 vs 真值码反量化(= oracle keep16)
  3. 音频: VAE 解码 -> mel-LSD vs keep16(模型引入的失真) / vs 原音频(参照系, 不是质量)
  4. f0(主产品): 自由运行准确率(总体 + 只统计有声帧), 对照"抄 outtune"/"抄上一帧"基线
注意 _lat.npy 是 **hard(argmax)读出**(infer_test_samples 的默认) —— 部署路径的数;
要看 soft/proj 读出用 soft_decode_test.py --ckpt <ckpt>。

多 step 对比(核心用途): --steps 11000,13000 —— 判断 phase 2(L2 对齐 + 新层权重)有没有用。
试听: --save-wav 每类单独成文件: {sid}_ori / {sid}_keep16 / {sid}_model_<step>(不合并)。
汇总落盘: <root>/eval_summary.json(以后每个 step 评一次可追曲线)。

用法(acestep env, 物理 GPU 0; 训练占 1-7):
    python eval_test_output.py --steps 11000,13000 --gpu 0 --save-wav /tmp/rvq_eval
"""
from __future__ import annotations

import os
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "audio_align_ace"))
sys.path.insert(0, str(_HERE))            # rvq 目录在最前: 两个目录都有 dataset.py
from ablate_rvq_layers import mel_db, mel_filterbank, mel_lsd, snr_db, write_wav  # noqa: E402
sys.path.insert(0, str(_HERE))            # ablate 模块级把 ace 插回最前, 必须重新置顶

from dataset import f0_to_bins  # noqa: E402
import dataset as _ds  # noqa: E402

assert "ace_rvq" in _ds.__file__, f"dataset 解析错: {_ds.__file__}"

from rvq_codebook import load_codebook  # noqa: E402
from vae_fsq import SR, decode_audio_stereo, decode_chunked, load_vae  # noqa: E402


def deq(cb, cs):
    """(Q,T) numpy 或 torch -> (T,64) torch cuda float32: 逐层码字求和。"""
    if torch.is_tensor(cs):
        cs = cs.detach().cpu().numpy()
    return sum(cb[q][torch.as_tensor(np.ascontiguousarray(cs[q])).long()]
               for q in range(cb.shape[0]))


def codes_qt(arr, T, Q):
    """落盘的 codes (T,Q) 或 (Q,T) -> 统一 (Q,T)。"""
    a = np.asarray(arr)
    if a.ndim == 2 and a.shape[0] == T and a.shape[1] == Q:
        return a.T
    if a.ndim == 2 and a.shape[0] == Q:
        return a
    raise ValueError(f"codes 形状 {a.shape} 与 T={T}, Q={Q} 不符")


def f0_acc(pred, tgt, voiced=None):
    ok = pred == tgt
    if voiced is None:
        return float(ok.mean())
    n = int(voiced.sum())
    return float((ok & voiced).sum() / n) if n else 0.0


def load_ori_npz(path):
    """meta(src) + rvq_codes + f0/pd, 一次读出(copy 防 non-writable 警告)。"""
    with np.load(path, allow_pickle=False) as z:
        m = z["meta"]
        src = json.loads(m.item() if getattr(m, "ndim", 1) == 0 else str(m))["src"]
        return (src, np.asarray(z["rvq_codes"]).copy(),
                np.asarray(z["f0"]).copy(), np.asarray(z["pd"]).copy())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/test_output/audio_align_ace_rvq")
    p.add_argument("--steps", default="", help="逗号分隔 step 目录名; 留空=只测最新的")
    p.add_argument("--cache-dir", default=str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/data/cache")
    p.add_argument("--codebook",
                   default=str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/audio_align_ace_rvq/rvq_codebook.npy")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--save-wav", default="",
                   help="出试听 wav 的目录(空=不出): {sid}_ori / {sid}_keep16 / {sid}_model_<step>")
    p.add_argument("--json", default="", help="汇总 json 路径(空=写 <root>/eval_summary.json)")
    args = p.parse_args()

    root = Path(args.root)
    steps = ([s.strip() for s in args.steps.split(",") if s.strip()] if args.steps
             else sorted((d.name for d in root.iterdir() if d.name.isdigit()), key=int)[-1:])
    valid = []
    for s in steps:
        if (root / s).is_dir() and any((root / s).glob("*_lat.npy")):
            valid.append(s)
        else:
            print(f"跳过 step {s}: 目录不存在或没有 *_lat.npy")
    steps = valid
    if not steps:
        sys.exit(f"{root} 下没有可测的 step 目录")
    print(f"评测 step: {', '.join(steps)}  (顺序 = A/B 拼接顺序, 小的在前)\n")

    device = f"cuda:{args.gpu}"
    codebook = load_codebook(args.codebook, device=device)
    Q = codebook.shape[0]
    vae = load_vae(device=device, dtype="float32")
    fb = mel_filterbank()
    mon = lambda w: w.mean(axis=0).numpy()                                  # noqa: E731
    cache = Path(args.cache_dir)

    # ids = 各选中 step 的并集
    ids = sorted({f.name[:-8] for s in steps for f in (root / s).glob("*_lat.npy")})

    rows, ref, ab = [], {}, {}
    for sid in ids:
        try:
            src, codes_full, f0_full, pd_full = load_ori_npz(cache / "ori" / f"{sid}.npz")
            with np.load(cache / "outtune" / f"{sid}.npz", allow_pickle=False) as z:
                f0_ot = np.asarray(z["f0"]).copy()
                pd_ot = np.asarray(z["pd"]).copy()
        except Exception as e:  # noqa: BLE001
            print(f"跳过 {sid}: cache 读取失败 {e}")
            continue

        # ---- 每步一次的评测 ----
        per_step = {}
        for s in steps:
            d = root / s
            if not any(d.glob(f"{sid}_lat.npy")):
                continue
            try:
                lat_m = torch.from_numpy(np.load(d / f"{sid}_lat.npy")).float().to(device)
                codes_m = codes_qt(np.load(d / f"{sid}_codes.npy"), lat_m.shape[0], Q)
                f0_m = np.asarray(np.load(d / f"{sid}_f0_bins.npy"))
            except Exception as e:  # noqa: BLE001
                print(f"跳过 {s}/{sid}: 落盘产物读取失败 {e}")
                continue
            T = min(lat_m.shape[0], codes_full.shape[1])
            codes_t = torch.from_numpy(codes_full[:, :T]).to(device)
            lat_t = deq(codebook, codes_full[:, :T])
            wav_t = decode_chunked(lat_t, vae, torch.float32)
            wav_m = decode_chunked(lat_m[:T], vae, torch.float32)
            n = min(wav_t.shape[-1], wav_m.shape[-1])
            wav_t, wav_m = wav_t[:, :n], wav_m[:, :n]

            pred = torch.from_numpy(codes_m[:T]).to(device)
            acc_l = (pred == codes_t).float().mean(dim=1).cpu().numpy()
            hit_all = float((pred == codes_t).all(dim=0).float().mean())

            f0_t = f0_to_bins(f0_full[:T * 4], pd_full[:T * 4], T)
            n_f = min(len(f0_m), len(f0_t))
            f0_t, f0_m = f0_t[:n_f], f0_m[:n_f]
            voiced = f0_t > 0
            m_t = mel_db(mon(wav_t), fb)
            m_m = mel_db(mon(wav_m), fb)
            m = dict(step=s, sid=sid, T=T,
                     acc_l0=float(acc_l[0]), acc_mean=float(acc_l.mean()), hit_all=hit_all,
                     lat_snr=snr_db(lat_t, lat_m),
                     cos=float(torch.nn.functional.cosine_similarity(
                         lat_t.double().flatten(), lat_m.double().flatten(), dim=0)),
                     gain=float(lat_m.double().pow(2).sum() / lat_t.double().pow(2).sum()),
                     mel_lsd=mel_lsd(m_t, m_m),
                     f0_all=float((f0_m == f0_t).mean()),
                     f0_voiced=f0_acc(f0_m, f0_t, voiced))
            per_step[s] = (m, wav_m, codes_t)

        if not per_step:
            continue

        # ---- 参照系(每首一次, 与 step 无关) ----
        s0 = next(s for s in steps if s in per_step)
        m0, wav_m0, _ = per_step[s0]
        T0 = m0["T"]
        wav_o = decode_audio_stereo(src)[:, : min(T0 * 1920, wav_m0.shape[-1])]
        m_o = mel_db(mon(wav_o), fb)
        lat_t0 = deq(codebook, torch.from_numpy(codes_full[:, :T0]).to(device))
        wav_t0 = decode_chunked(lat_t0, vae, torch.float32)
        m_t0 = mel_db(mon(wav_t0), fb)
        f0_t0 = f0_to_bins(f0_full[:T0 * 4], pd_full[:T0 * 4], T0)
        voiced0 = f0_t0 > 0
        f0_ot_b = f0_to_bins(f0_ot[:T0 * 4], pd_ot[:T0 * 4], T0)[:len(f0_t0)]
        f0_prev_b = np.concatenate([f0_t0[:1], f0_t0[:-1]])
        ref[sid] = dict(
            mel_keep16_vs_ori=mel_lsd(m_o, m_t0),
            mel_model_vs_ori=mel_lsd(m_o, mel_db(mon(wav_m0), fb)),
            f0_base_ot=f0_acc(f0_ot_b, f0_t0, voiced0),
            f0_base_prev=f0_acc(f0_prev_b, f0_t0, voiced0))
        ab[sid] = dict(wav_o=wav_o, keep16=wav_t0, **{s: per_step[s][1] for s in steps})

        # ---- 明细表 ----
        print(f"== {sid} ({T0 / 25.0:.0f}s, 8 首之一)")
        print(f"   {'step':>6} {'acc_l0':>7} {'acc均':>6} {'全对':>7} {'latSNR':>8} "
              f"{'余弦':>6} {'能量比':>7} {'melLSD':>7} {'f0':>6} {'f0有声':>7}")
        for s in steps:
            if s not in per_step:
                continue
            m = per_step[s][0]
            print(f"   {s:>6} {m['acc_l0']:>7.3f} {m['acc_mean']:>6.3f} {m['hit_all']:>7.4f} "
                  f"{m['lat_snr']:>7.2f}d {m['cos']:>6.3f} {m['gain']:>7.3f} "
                  f"{m['mel_lsd']:>6.2f}d {m['f0_all']:>6.3f} {m['f0_voiced']:>7.3f}")
            rows.append(m)
        print(f"   [参照] keep16 vs 原音频 mel-LSD {ref[sid]['mel_keep16_vs_ori']:.2f}dB | "
              f"f0 基线: 抄ot {ref[sid]['f0_base_ot']:.3f} / 抄上一帧 {ref[sid]['f0_base_prev']:.3f}")
        print()

    if not rows:
        sys.exit("没有评出任何样本")

    # ---- 每 step 汇总 + delta ----
    keys = ("acc_l0", "acc_mean", "hit_all", "lat_snr", "cos", "gain",
            "mel_lsd", "f0_all", "f0_voiced")
    print("=" * 96)
    print("== 每 step 汇总(各首平均)")
    print(f"   {'step':>6} " + " ".join(f"{k:>8}" for k in keys))
    means = {}
    for s in steps:
        rs = [r for r in rows if r["step"] == s]
        if not rs:
            continue
        means[s] = {k: float(np.mean([r[k] for r in rs])) for k in keys}
        print(f"   {s:>6} " + " ".join(f"{means[s][k]:>8.3f}" for k in keys))
    if len(means) == 2:
        a, b = sorted(means, key=int)
        d = {k: means[b][k] - means[a][k] for k in keys}
        print(f"   {'delta':>6} " + " ".join(f"{d[k]:>+8.3f}" for k in keys)
              + f"   ({b} - {a}; melLSD/f0 越低越好, f0 帧准确率越高越好)")
        # 好坏方向提示
        verdict = []
        if d["mel_lsd"] < 0: verdict.append("模型引入失真 ↓")
        if d["f0_voiced"] > 0: verdict.append("f0 有声准确率 ↑")
        if d["acc_l0"] > 0: verdict.append("层0 acc ↑")
        if d["lat_snr"] > 0: verdict.append("latent SNR ↑")
        print(f"   -> phase 2 效果: {', '.join(verdict) if verdict else '无改善信号'}")
    print("=" * 96)

    # ---- 试听(每类单独文件, 不合并成一个) ----
    if args.save_wav:
        out = Path(args.save_wav)
        out.mkdir(parents=True, exist_ok=True)
        n_w = 0
        for sid, w in ab.items():
            write_wav(out / f"{sid}_ori.wav", w["wav_o"])
            write_wav(out / f"{sid}_keep16.wav", w["keep16"])
            n_w += 2
            for s in steps:
                if s in w:
                    write_wav(out / f"{sid}_model_{s}.wav", w[s])
                    n_w += 1
        print(f"\n试听已写 {n_w} 个 wav 到 {out} "
              f"(每类单独: {{sid}}_ori / {{sid}}_keep16 / {{sid}}_model_<step>)")

    # ---- json ----
    jp = Path(args.json) if args.json else root / "eval_summary.json"
    with open(jp, "w", encoding="utf-8") as f:
        json.dump({"steps": steps, "rows": rows, "reference": ref,
                   "means": {s: means[s] for s in means}}, f, ensure_ascii=False, indent=1)
    print(f"汇总 json: {jp}")


if __name__ == "__main__":
    main()
