#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""模型自回归生成的码 vs oracle 真值码, 在同一窗口做 A/B 试听 + 逐层准确率。

为什么这么设计: `infer_ckpt.py` 存的是模型自己预测的码反量化出的 latent。要判断"模型预测
得准不准", 必须跟"用真值码反量化"比 —— 两者走**完全相同的 dequantize -> decode_chunked**,
只有码不同, 所以差别被隔离成"模型预测码的代价", 而这正是我们要听的东西。

    ori     原始音频(参考)
    keep16  真值 RVQ 码反量化 = 码本天花板(vae_only 与它的差已在 ablate 里听过, 这里省掉)
    model   模型自回归预测的码(每步喂自己的预测)

另外报两个训练日志里**看不到**的数:
  1. 生成码的逐层准确率 —— 训练日志的 acc_l 是 teacher forcing 下的, 推理是喂自己的预测,
     误差会累积, 两者可能差很多。
  2. model vs keep16 的 latent SNR / mel-LSD / wav SNR。

用法(acestep env, 物理 GPU 0):
    python listen_model.py --in-dir /tmp/rvq_model_listen --out-dir /tmp/rvq_model_listen
"""
from __future__ import annotations

import os
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "audio_align_ace"))

from ablate_rvq_layers import mel_db, mel_filterbank, mel_lsd, snr_db, write_wav  # noqa: E402
from rvq_codebook import load_codebook  # noqa: E402
from vae_fsq import SR, decode_audio_stereo, decode_chunked, load_vae  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in-dir", default="/tmp/rvq_model_listen")
    p.add_argument("--out-dir", default=None, help="默认同 in-dir")
    p.add_argument("--cache-dir", default=str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/data/cache")
    p.add_argument("--codebook",
                   default=str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/audio_align_ace_rvq/rvq_codebook.npy")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--ids", default="", help="逗号分隔; 留空=扫 in-dir 里所有 *_lat.npy")
    p.add_argument("--lat-name", default="{sid}_lat.npy",
                   help="latent 文件名模板; 三种读出: {sid}_lat.npy(hard) / _lat_soft.npy / _lat_proj.npy")
    p.add_argument("--tag", default="hard", help="输出文件名后缀, 用来区分不同读出")
    p.add_argument("--concat", action="store_true", default=True)
    args = p.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir) if args.out_dir else in_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    device = f"cuda:{args.gpu}"

    pat = args.lat_name.replace("{sid}", "*")
    ids = ([s.strip() for s in args.ids.split(",") if s.strip()] if args.ids
           else sorted(f.name[: -len(pat) + 1] for f in in_dir.glob(pat)))
    if not ids:
        sys.exit(f"{in_dir} 里没有 *_lat.npy, 先跑 infer_ckpt.py")

    codebook = load_codebook(args.codebook, device=device)
    Q = codebook.shape[0]
    vae = load_vae(device=device, dtype="float32")
    fb = mel_filterbank()
    mon = lambda w: w.mean(axis=0).numpy()                                  # noqa: E731

    summary = []
    for sid in ids:
        lat_p = in_dir / args.lat_name.format(sid=sid)
        if not lat_p.exists():
            print(f"跳过 {sid}: 缺 {lat_p.name}")
            continue
        lat_m = torch.from_numpy(np.load(lat_p)).float().to(device)          # (T,64) 模型预测
        T = lat_m.shape[0]

        # 真值码(同一个窗口 [0,T)), 反量化 -> 与 model 同一条算子
        with np.load(Path(args.cache_dir) / "ori" / f"{sid}.npz", allow_pickle=False) as z:
            meta = z["meta"]
            src = json.loads(meta.item() if getattr(meta, "ndim", 1) == 0 else str(meta))["src"]
            codes_t = np.asarray(z["rvq_codes"])                             # (Q,T_full)
        codes_t = torch.from_numpy(codes_t[:, :T]).long().to(device)
        lat_t = sum(codebook[q][codes_t[q]] for q in range(Q))               # (T,64)

        wav_o = decode_audio_stereo(src)[:, : T * 1920]
        wav_t = decode_chunked(lat_t, vae, torch.float32)
        wav_m = decode_chunked(lat_m, vae, torch.float32)

        n = min(wav_o.shape[-1], wav_t.shape[-1], wav_m.shape[-1])
        wav_o, wav_t, wav_m = wav_o[:, :n], wav_t[:, :n], wav_m[:, :n]

        # ---- 逐层准确率(推理路径, 喂自己的预测)----
        codes_m = np.load(in_dir / f"{sid}_codes.npy")                       # (T,Q) int16
        codes_m = torch.from_numpy(np.asarray(codes_m)).long().to(device)
        if codes_m.shape[0] == T and codes_m.ndim == 2:
            pred = codes_m.T                                                 # (Q,T)
            acc_l = (pred == codes_t[:, :T]).float().mean(dim=1).cpu().numpy()
        else:
            acc_l = np.full(Q, np.nan)
        e_pred = sum(codebook[q][pred[q]] for q in range(Q))
        print(f"\n== {sid}: {T} 帧 ({T / 25.0:.1f}s), {n / SR:.1f}s 音频")
        print("   逐层准确率(推理/自回归): " + " ".join(f"{a:.3f}" for a in acc_l))
        print(f"   整体码命中(全 16 层全对): {(pred == codes_t[:, :T]).all(dim=0).float().mean().item():.4f}")
        print(f"   预测码 latent SNR vs 真值码: {snr_db(lat_t, e_pred):.2f}dB "
              f"(模型输出 latent vs 真值码 {snr_db(lat_t, lat_m):.2f}dB)")

        m_t, m_m, m_o = mel_db(mon(wav_t), fb), mel_db(mon(wav_m), fb), mel_db(mon(wav_o), fb)
        print(f"   vs keep16: latent SNR {snr_db(lat_t, lat_m):>6.2f}dB | "
              f"mel-LSD {mel_lsd(m_t, m_m):>5.2f}dB | wav SNR {snr_db(wav_t, wav_m):>6.2f}dB")
        print(f"   [参照] keep16 vs 原音频: mel-LSD {mel_lsd(m_o, m_t):>5.2f}dB "
              f"(决定听感上限, 不是模型的问题)")
        summary.append((sid, float(acc_l[0]), float(snr_db(lat_t, lat_m)),
                        float(mel_lsd(m_t, m_m))))

        sep = torch.zeros(2, int(0.5 * SR))
        seq = []
        for name, w in (("ori", wav_o), ("keep16", wav_t), ("model", wav_m)):
            # 文件名带 tag: 否则 hard 和 proj 两趟会互相覆盖 (sid)_model.wav
            write_wav(out_dir / f"{sid}_{name}_{args.tag}.wav", w)
            seq += [w, sep]
        if args.concat:
            write_wav(out_dir / f"{sid}_AB_{args.tag}.wav", torch.cat(seq, dim=1))

    if summary:
        print(f"\n\n{'=' * 78}\n== 汇总(层0准确率 / latent SNR / mel-LSD vs oracle)\n{'=' * 78}")
        print(f"  {'id':>8} {'acc_l0':>8} {'lat SNR':>9} {'mel-LSD':>9}")
        for sid, a0, s, l in summary:
            print(f"  {sid:>8} {a0:>8.3f} {s:>8.2f}dB {l:>8.2f}dB")
        print(f"  {'平均':>8} {np.mean([x[1] for x in summary]):>8.3f} "
              f"{np.mean([x[2] for x in summary]):>8.2f}dB "
              f"{np.mean([x[3] for x in summary]):>8.2f}dB")
        print(f"\n  连播文件(顺序 ori -> keep16 -> model): " +
              ", ".join(f"{s}_AB_{args.tag}.wav" for s, *_ in summary))
    print(f"\n输出目录 {out_dir}")


if __name__ == "__main__":
    main()
