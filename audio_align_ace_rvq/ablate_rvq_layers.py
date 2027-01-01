#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RVQ 逐层消融: 只保留前 c 层码字(其余层的分量置 0), 渲染音频, 看音质从哪层开始可接受。

动机: 训练里高层 RVQ 的 acc 极低(layer8 之后只有 0.007~0.02), 但如果高层本来就不携带
可听信息, 那它们"预测不准"对音质无害。本脚本量出"丢掉哪一层还听不出来"的界线, 作为
砍 Q / 调整 rvq_layer_decay / 给高层降权的依据。

做法(纯 VAE+RVQ 编解码, 不涉及 transformer):
    音频 -> VAE encode -> lat(T,64) -> rvq_encode -> codes(Q,T)
    c = 0..Q: lat_c = sum_{q<c} cb[q][codes[q]]     # q>=c 的 RVQ 分量置 0
              wav_c = VAE decode(lat_c)
参考点:
    keep16   完整 16 层重构 = RVQ 自身的上限
    vae_only 不做任何量化 = 整条管线的天花板

指标(以及为什么这么选):
    lat SNR          vs 真实 latent           表示保真度, 干净单调
    mel-LSD(full)    vs keep16 的 mel 对数谱   听感代理; 有静音门限, 不受本底噪声污染
    wav SNR(full)    vs keep16 音频           波形级, 对相位敏感, 只作参考
  注意 "对原音频" 的任何指标都不是质量指标: ACE VAE 自己 encode->decode 就只有 ~4dB 波形
  SNR(mel-LSD 也很大), 那是 VAE 的有损, 不代表这条消融有损。所以留了 vae_only 这个天花板
  作参照——变体的指标要跟它比, 不是跟原音频比。

所有变体走完全相同的 decode_chunked(同 T 同分块), 块边界伪影共模, 在 vs-full16 的指标里
互相抵消, 剩下的就是"丢掉那几层"的净影响。

用法(acestep env, 跑在空闲的物理 GPU 0; 训练占 GPU 1-7):
    python ablate_rvq_layers.py --ids 200070 --gpu 0 --out /tmp/rvq_ablate --concat
"""
from __future__ import annotations

import os
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ACE_DIR = str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/audio_align_ace"
sys.path.insert(0, ACE_DIR)
sys.path.insert(0, str(Path(__file__).resolve().parent))

from vae_fsq import SR, decode_audio_stereo, decode_chunked, encode_chunked, load_vae  # noqa: E402
from rvq_codebook import load_codebook, rvq_encode  # noqa: E402

N_FFT = 1024
HOP = 256


def snr_db(x: torch.Tensor, y: torch.Tensor) -> float:
    """10log10(||x||^2 / ||x-y||^2), 分母是误差能量。"""
    sig = x.double().pow(2).sum().item()
    err = (x.double() - y.double()).pow(2).sum().item()
    return 10.0 * np.log10(sig / max(err, 1e-12))


# --------------------------------------------------------------------------- #
# mel 谱 + 门限化的 LSD
# --------------------------------------------------------------------------- #
def mel_filterbank(sr: int = SR, n_fft: int = N_FFT, n_mel: int = 64,
                   fmin: float = 30.0, fmax: float = 16000.0) -> np.ndarray:
    """(n_mel, n_fft//2+1) 三角 mel 滤波器组。自己写, 免依赖。"""
    hz2mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)          # noqa: E731
    mel2hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)        # noqa: E731
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    pts = mel2hz(np.linspace(hz2mel(fmin), hz2mel(fmax), n_mel + 2))
    fb = np.zeros((n_mel, freqs.shape[0]), dtype=np.float32)
    for i in range(n_mel):
        lo, ce, hi = pts[i], pts[i + 1], pts[i + 2]
        up = (freqs >= lo) & (freqs <= ce)
        dn = (freqs > ce) & (freqs <= hi)
        fb[i, up] = ((freqs[up] - lo) / max(ce - lo, 1e-9)).astype(np.float32)
        fb[i, dn] = ((hi - freqs[dn]) / max(hi - ce, 1e-9)).astype(np.float32)
    return fb


def mel_db(x: np.ndarray, fb: np.ndarray, n_fft: int = N_FFT, hop: int = HOP
           ) -> np.ndarray:
    """单声道 float32 -> mel 对数功率谱 dB, shape (帧数, n_mel)。

    分块算: 整首 286s 用 sliding_window_view 会展开成几十 GB。
    """
    w = np.hanning(n_fft).astype(np.float32)
    nf = 1 + (len(x) - n_fft) // hop
    out = np.empty((nf, fb.shape[0]), dtype=np.float32)
    step = 4096
    for s in range(0, nf, step):
        e = min(s + step, nf)
        idx = np.arange(s, e) * hop
        frames = np.stack([x[i:i + n_fft] for i in idx]) * w
        p = np.abs(np.fft.rfft(frames, axis=1)) ** 2
        out[s:e] = 10.0 * np.log10(np.maximum(p @ fb.T, 1e-10))
    return out


def mel_lsd(a: np.ndarray, b: np.ndarray, frame_gate: float = 50.0) -> float:
    """mel 对数谱的 RMS 距离(dB), 只统计"参考谱有内容"的帧。

    不做门限的话, 静音段(mel 全在 -100dB 附近)的重建本底噪声会贡献 40dB 的差, 把
    RMS 撑到 20dB+ 这种毫无意义的数字。门限: 帧峰值低于全局峰值 frame_gate 的帧不算。
    """
    n = min(a.shape[0], b.shape[0])
    a, b = a[:n], b[:n]
    fmax = a.max(axis=1)
    keep = fmax > (fmax.max() - frame_gate)
    if not keep.any():
        return 0.0
    d = (a[keep].astype(np.float64) - b[keep].astype(np.float64)) ** 2
    return float(np.sqrt(d.mean()))


def loudest_window(x: np.ndarray, sec: float, sr: int = SR) -> int:
    """能量最大的 sec 秒窗口起点(样本下标), 让试听片段落在有内容的地方。

    x 可以是 (2,S) 或 (S,); 注意样本数是最后一维, 不是 len(x)。
    """
    n = int(sec * sr)
    S = x.shape[-1]
    if n >= S:
        return 0
    mono = x.mean(axis=0) if x.ndim == 2 else x
    blk = sr // 10
    nb = S // blk
    e = (mono[:nb * blk].astype(np.float64).reshape(nb, blk) ** 2).sum(axis=1)
    cs = np.concatenate([[0.0], np.cumsum(e)])
    w = int(sec * 10)
    if nb <= w:
        return 0
    return int(np.argmax(cs[w:] - cs[:-w])) * blk


def write_wav(path: Path, wav: torch.Tensor, sr: int = SR):
    import soundfile as sf
    sf.write(str(path), wav.T.cpu().numpy(), sr, subtype="PCM_16")


def run_one(sid, wav, vae, codebook, device, out_dir, args):
    Q = codebook.shape[0]
    print(f"\n{'=' * 84}\n== {sid}: {wav.shape[-1] / SR:.1f}s, Q={Q}, V={codebook.shape[1]}, "
          f"D={codebook.shape[2]} ==\n{'=' * 84}")

    lat = encode_chunked(wav, vae, torch.float32)                       # [T,64]
    codes = torch.from_numpy(rvq_encode(lat, codebook)).to(device).long()   # (Q,T)
    T = lat.shape[0]
    print(f"  latent {tuple(lat.shape)}  codes {tuple(codes.shape)}")

    # ---- 每层贡献的能量占比 ----
    contrib = torch.stack([codebook[q][codes[q]] for q in range(Q)])    # (Q,T,64)
    e_layer = contrib.double().pow(2).sum(dim=(1, 2))
    e_total = e_layer.sum().item()
    cum = torch.cumsum(e_layer, dim=0)
    print(f"\n  每层码字贡献的能量(占各层总和的比例):")
    print(f"    {'层':>3} {'本层占比':>9} {'累计 0..q':>10} {'丢 q>=c 后剩余':>14}")
    for q in range(Q):
        print(f"    {q:>3} {e_layer[q].item() / e_total * 100:>8.3f}% "
              f"{cum[q].item() / e_total * 100:>9.2f}% "
              f"{100 * (1 - cum[q - 1].item() / e_total) if q > 0 else 100.0:>13.3f}%")
    print(f"  注: 各层贡献之和 / 真实 latent 能量 = "
          f"{e_total / lat.double().pow(2).sum().item():.6f}")

    # ---- 逐 c 重建 ----
    rec = {}
    for c in range(0, Q + 1):
        lat_c = contrib[:c].sum(dim=0) if c > 0 else torch.zeros_like(lat)
        rec[c] = decode_chunked(lat_c, vae, torch.float32)
    wav_vae = decode_chunked(lat, vae, torch.float32)                   # 不量化

    n = min(wav.shape[-1], *(v.shape[-1] for v in rec.values()), wav_vae.shape[-1])
    wav_o, full = wav[:, :n], rec[Q][:, :n]
    fb = mel_filterbank()
    mon = lambda w: w.mean(axis=0).numpy()                              # noqa: E731
    m_full = mel_db(mon(full), fb)
    m_vae = mel_db(mon(wav_vae[:, :n]), fb)
    m_o = mel_db(mon(wav_o), fb)
    print(f"\n  对齐到 {n} 样本 ({n / SR:.1f}s)")

    # ---- 指标表 ----
    print(f"\n  {'c(保留层数)':>12} {'lat SNR':>9} {'mel-LSD vs full16':>18} "
          f"{'wav SNR vs full16':>18}  说明")
    rows = []
    for c in range(0, Q + 1):
        lat_c = contrib[:c].sum(dim=0) if c > 0 else torch.zeros_like(lat)
        ls = snr_db(lat, lat_c)
        if c == Q:
            ld, wf = 0.0, 999.0
        else:
            ld = mel_lsd(m_full, mel_db(mon(rec[c][:, :n]), fb))
            wf = snr_db(full, rec[c][:, :n])
        rows.append((c, ls, ld, wf))
        tag = "完整重构(RVQ 上限)" if c == Q else ("全 0 分量, 无信息" if c == 0 else "")
        print(f"  {c:>12} {ls:>8.2f}dB {ld:>17.2f}dB {wf:>17.2f}dB  {tag}")

    ls_v = snr_db(full, wav_vae[:, :n])
    print(f"  {'vae_only':>12} {'   inf':>9} {mel_lsd(m_full, m_vae):>17.2f}dB "
          f"{ls_v:>17.2f}dB  不量化(管线天花板)")
    print(f"\n  [相对原音频, 不是质量指标, 仅供了解 VAE 本底]")
    print(f"    vae_only : wav SNR {snr_db(wav_o, wav_vae[:, :n]):>7.2f}dB   "
          f"mel-LSD {mel_lsd(m_o, m_vae):>6.2f}dB")
    print(f"    keep16   : wav SNR {snr_db(wav_o, full):>7.2f}dB   "
          f"mel-LSD {mel_lsd(m_o, m_full):>6.2f}dB")

    # ---- 落盘 ----
    off = loudest_window(wav_o.numpy(), args.excerpt_sec) if args.excerpt_sec > 0 else 0
    ex = slice(off, off + int(args.excerpt_sec * SR))
    names = [("ori", wav_o), ("vae_only", wav_vae[:, :n])] + \
            [(f"keep{c:02d}", rec[c][:, :n]) for c in range(0, Q + 1)]
    for name, w in names:
        if args.full_wav:
            write_wav(out_dir / f"{sid}_{name}.wav", w)
        if args.excerpt_sec > 0:
            write_wav(out_dir / f"{sid}_{name}_ex.wav", w[:, ex])
    print(f"\n  片段起点 {off / SR:.1f}s (取能量最大处), 时长 {args.excerpt_sec:.0f}s")

    if args.concat:
        sep = torch.zeros(2, int(0.6 * SR))
        seq = []
        for name, w in names:
            seq += [w[:, ex] if args.excerpt_sec > 0 else w, sep]
        write_wav(out_dir / f"{sid}_SWEEP.wav", torch.cat(seq, dim=1))
        print(f"  已写连播文件 {sid}_SWEEP.wav (顺序: " + " -> ".join(n_ for n_, _ in names) + ")")
    print(f"  输出目录 {out_dir}")
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ids", required=True, help="逗号分隔歌曲 id(读 cache/ori/<id>.npz 的 src)")
    p.add_argument("--cache-dir", default=str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/data/cache")
    p.add_argument("--codebook",
                   default=str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/audio_align_ace_rvq/rvq_codebook.npy")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--out", default="/tmp/rvq_ablate")
    p.add_argument("--excerpt-sec", type=float, default=15.0)
    p.add_argument("--max-sec", type=float, default=0, help="只测前 N 秒(0=整首)")
    p.add_argument("--concat", action="store_true", help="另存把所有变体连起来的试听文件")
    p.add_argument("--full-wav", action="store_true", help="同时存整首 wav(很大)")
    args = p.parse_args()

    device = f"cuda:{args.gpu}"
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    codebook = load_codebook(args.codebook, device=device)
    print(f"码本 {args.codebook}: {tuple(codebook.shape)} (Q,V,D)")
    vae = load_vae(device=device, dtype="float32")

    ids = [s.strip() for s in args.ids.split(",") if s.strip()]
    all_rows = {}
    for sid in ids:
        with np.load(Path(args.cache_dir) / "ori" / f"{sid}.npz", allow_pickle=False) as z:
            m = z["meta"]
            src = json.loads(m.item() if getattr(m, "ndim", 1) == 0 else str(m))["src"]
        wav = decode_audio_stereo(src)
        if args.max_sec > 0:
            wav = wav[:, : int(args.max_sec * SR)]
        all_rows[sid] = run_one(sid, wav, vae, codebook, device, out_dir, args)

    if len(ids) > 1:
        Q = codebook.shape[0]
        print(f"\n\n{'=' * 84}\n== 多首汇总\n{'=' * 84}")
        for label, idx, unit in (("lat SNR (dB)", 1, "dB"), ("mel-LSD vs full16 (dB)", 2, "dB"),
                                 ("wav SNR vs full16 (dB)", 3, "dB")):
            print(f"\n  {label}")
            print(f"  {'c':>4} " + " ".join(f"{s:>10}" for s in ids))
            for c in range(0, Q + 1):
                cells = " ".join(f"{r[idx]:>10.2f}" for r in
                                 ([x for x in all_rows[s] if x[0] == c][0] for s in ids))
                print(f"  {c:>4} {cells}")


if __name__ == "__main__":
    main()
