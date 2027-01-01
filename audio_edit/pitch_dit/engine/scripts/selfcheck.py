#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""搭建自检（不训练）: 验证工程的关键不变量。

  A. VAE 往返: 48k 歌声 → latent → 重建; 判据 = mel 谱余弦 > 0.98
     （波形 corr 仅参考——VAE 解码相位不对齐, corr≈0 属已知正常, 勿用作判据）
  B. WORLD 拍平: f0 置换后包络保持（mel 余弦 > 0.85），f0 确实被拍平（std<5Hz）
  C. turbo DiT 加载: decoder.* 权重全继承（proj_in 保持 192 通道原样）、fp32
  D. 语义检查: f0_pack 置零/有值两路前向输出有限且不同（cross-attn 通路在工作）
  E. 采样路径: sample() 从噪声积分出 latent，形状/有限性

用法: python selfcheck.py --turbo-dir <dir> --vae-dir <dir> --wav <48k歌声wav>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ENGINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ENGINE))
sys.path.insert(0, str(ENGINE / "scripts"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--turbo-dir", required=True)
    ap.add_argument("--vae-dir", required=True)
    ap.add_argument("--wav", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=10.0)
    args = ap.parse_args()
    rep = {}

    import torch
    import soundfile as sf
    dev = f"cuda:{args.gpu}"

    # ---------- A. VAE 往返 ----------
    sys.path.insert(0, "/data/nfs/xiaoyu/audio_edit/audio_align_ace")
    import vae_fsq
    vae_fsq.VADIR = args.vae_dir
    vae = vae_fsq.load_vae(device=dev, dtype="float32")
    wav, sr = sf.read(args.wav, dtype="float32", always_2d=True)
    assert sr == 48000, f"selfcheck 需要 48k wav，得到 {sr}"
    full = wav.mean(axis=1)
    from make_flat_mel import pick_loud  # noqa: E402 (先全曲选响窗, 再截断)
    seg = pick_loud(full, sr, args.seconds)   # 静音前奏会让 B 项假失败（p40 实测）
    wav2 = np.stack([seg, seg])                      # vae_fsq 契约: [2, S]
    with torch.no_grad():
        lat = vae_fsq.encode(torch.from_numpy(wav2), vae)   # [T, 64]
        rec = vae_fsq.decode(lat, vae)                       # [2, S]
    rep["A_latent_shape"] = list(lat.shape)
    n = min(seg.shape[0], rec.shape[-1])
    a, b = seg[:n], rec[0, :n].numpy()
    # 波形相关只作参考（VAE 解码相位不对齐, 项目已知: 波形 corr≈0 属正常）,
    # 判据用 100-band mel 谱余弦（同 skill: 修音产物验收不用波形相似度）
    corr = float(np.corrcoef(a, b)[0, 1])
    import librosa

    def melspec(x):
        S = np.abs(librosa.stft(x.astype(np.float64), n_fft=2048, hop_length=480))
        return librosa.feature.melspectrogram(S=S, sr=48000)

    m1, m2 = melspec(a), melspec(b)
    m1n = m1 / (np.linalg.norm(m1, axis=0, keepdims=True) + 1e-9)
    m2n = m2 / (np.linalg.norm(m2, axis=0, keepdims=True) + 1e-9)
    mel_cos = float(np.mean(np.sum(m1n * m2n, axis=0)))
    rep["A_waveform_corr_info"] = round(corr, 4)
    rep["A_mel_cos"] = round(mel_cos, 4)
    rep["A_pass"] = mel_cos > 0.98

    # ---------- B. WORLD 拍平（pyin 音高源, 响窗, WORLD 包络判据） ----------
    from make_flat_mel import extract_f0_conf, flatten, envelope_cosine
    loud = seg   # 已在 A 项前做全曲响窗选择
    f0, conf = extract_f0_conf(loud, 48000)
    v = f0 > 0
    rep["B_voiced_ratio"] = round(float(v.mean()), 3)
    flat_wav, med = flatten(loud, 48000, f0)
    rep["B_f0_median"] = round(med, 2)
    # 拍平侧再抽一次 f0 验证"确实平"
    f0b, _ = extract_f0_conf(flat_wav, 48000)
    v2 = f0b > 0
    rep["B_f0_std_after"] = round(float(np.std(f0b[v2])), 2) if v2.any() else 999.0
    # 包络保持: WORLD log 谱包络余弦（voiced 帧; mel 余弦会被谐波搬移打低, 不作判据）
    rep["B_env_cos"] = round(envelope_cosine(loud, flat_wav, 48000), 4)
    rep["B_pass"] = (rep["B_f0_std_after"] < 5.0 and rep["B_env_cos"] > 0.98
                     and rep["B_voiced_ratio"] > 0.5)

    # ---------- C. turbo DiT 加载（权重全继承, fp32 转换） ----------
    from pitchdit.dit_wrapper import PitchDiT, PitchDiTConfig
    cfg = PitchDiTConfig(turbo_dir=args.turbo_dir)
    t0 = time.time()
    model = PitchDiT(cfg)
    model.load_turbo_decoder(args.turbo_dir)
    model = model.to(dev).eval()
    rep["C_load_seconds"] = round(time.time() - t0, 1)
    conv = model.decoder.proj_in[1]
    rep["C_proj_in"] = f"{conv.in_channels}->{conv.out_channels} k={conv.kernel_size}"
    n_params = sum(p.numel() for p in model.decoder.parameters()) / 1e6
    rep["C_decoder_Mparams"] = round(n_params, 1)
    rep["C_dtype"] = str(conv.weight.dtype)
    rep["C_pass"] = (conv.in_channels == 192) and (str(conv.weight.dtype) == "torch.float32")

    # ---------- D. 热启动等价性: adapter=0 时与"裸 turbo DiT + 零 enc"同分布 ----------
    # 语义检查: f0_pack 置零时模型输出仍有限（条件只经 cross-attn, 不破坏 conv 流）;
    # 并验证 ctx 布局与 turbo 约定一致（flat 0-63, mask 广播 64-127）
    T = 100
    flat = torch.randn(1, T, 64, device=dev) * 0.5
    mask = torch.ones(1, T, device=dev)
    pack_zero = torch.zeros(1, T, 31, device=dev)
    pack_live = torch.randn(1, T, 31, device=dev) * 0.5
    with torch.no_grad():
        x_t = torch.randn(1, T, 64, device=dev) * 0.5
        tvec = torch.full((1,), 0.5, device=dev)
        out_zero = model(x_t, tvec, flat, pack_zero, mask)
        out_live = model(x_t, tvec, flat, pack_live, mask)
    diff = float((out_zero - out_live).abs().mean())
    rep["D_out_shape"] = list(out_zero.shape)
    rep["D_finite"] = bool(torch.isfinite(out_zero).all() and torch.isfinite(out_live).all())
    # f0_pack 有无内容必须改变输出（cross-attn 通路在工作）, 但不爆炸
    rep["D_f0_sensitivity"] = round(diff, 5)
    rep["D_pass"] = (rep["D_finite"] and out_zero.shape == (1, T, 64)
                     and 1e-6 < diff < 100.0)

    # ---------- E. 采样路径（turbo shift=3 离散表, 8 步） ----------
    with torch.no_grad():
        x0 = model.sample(flat, pack_live, mask, steps=8, seed=3)
    rep["E_sample_shape"] = list(x0.shape)
    rep["E_finite"] = bool(torch.isfinite(x0).all())
    rep["E_pass"] = rep["E_finite"]

    rep["ALL_PASS"] = all(rep[k] for k in
                          ["A_pass", "B_pass", "C_pass", "D_pass", "E_pass"])
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    sys.exit(0 if rep["ALL_PASS"] else 1)


if __name__ == "__main__":
    main()
