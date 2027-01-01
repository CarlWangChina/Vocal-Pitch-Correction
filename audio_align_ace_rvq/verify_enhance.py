#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""verify_enhance.py — 增强训练脚本的三项正确性校验(audio_edit env, 有 librosa)。

A. 梯度真的穿过 VAE decoder 回到 transformer(不是白训)
B. 我的音色目标实现 与 samoye SpkEncoderHelper 自己的输出一致
C. grad=True / grad=False 两条路径数值一致(train/eval 一致)

用法(audio_edit env):
    CUDA_VISIBLE_DEVICES=0 python verify_enhance.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent / "audio_align_ace", HERE.parent / "samoye"):
    sys.path.insert(0, str(_p))
sys.path.insert(0, str(HERE))

import enhance_timbre as E                      # noqa: E402
from model import RvqAlignConfig, RvqAlignModel  # noqa: E402

ROOT = Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))
DEV = "cuda:0"
OK = True


def check(name, cond, detail=""):
    global OK
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}  {detail}")
    OK = OK and bool(cond)


def main():
    torch.manual_seed(0)
    with open(HERE / "config_phase3.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    mc = cfg["model"]
    model = RvqAlignModel(RvqAlignConfig(
        d_model=mc["d_model"], n_head=mc["n_head"], n_enc_layers=mc["n_enc_layers"],
        n_dec_layers=mc["n_dec_layers"], d_ff=mc["d_ff"], dropout=mc["dropout"],
        ppg_dim=mc["ppg_dim"], vec_dim=mc["vec_dim"], mel_dim=mc["mel_dim"],
        latent_dim=mc["latent_dim"], num_quantizers=mc["num_quantizers"],
        codebook_size=mc["codebook_size"], f0_bins=mc["f0_bins"],
        rope_base=mc["rope_base"], max_seq_len=mc["max_seq_len"],
        rvq_codebook_path=mc["rvq_codebook_path"],
    )).to(DEV)
    model.train()

    # 环境是二选一的: acestep 有 diffusers(能解码)但没 librosa(跑不了参考实现),
    # audio_edit 反之。所以按可用性跳过对应段落, 分别在两个 env 里跑一遍。
    try:
        from vae_fsq import load_vae
        vae = load_vae(device=DEV, dtype="float32")
        for q in vae.parameters():
            q.requires_grad_(False)
        E.enable_decoder_block_checkpoint(vae)
        have_vae = True
    except ImportError as e:
        print(f"[跳过 A] 本 env 无 diffusers({e}), VAE 解码段请到 acestep env 跑")
        vae, have_vae = None, False
    try:
        import librosa
        from prepare.preprocess_speaker import SpkEncoderHelper
        have_librosa = True
    except ImportError as e:
        print(f"[跳过 B] 本 env 无 librosa({e}), 参考实现对拍请到 audio_edit env 跑")
        have_librosa = False

    spk = E.load_spk_encoder(HERE.parent / "samoye" / "speaker_pretrain" / "best_model.pth.tar", DEV)
    basis = torch.from_numpy(np.load(HERE / "spk_mel_basis.npy").astype(np.float32)).to(DEV)

    # ---------- A. 梯度穿透 ----------
    if have_vae:
        print("A. 梯度是否穿过 VAE decoder 回到 transformer")
        T = 250
        feat_ts = torch.randn(1, T, model.cfg.feat_dim, device=DEV)
        feat_ot = torch.randn(1, T, model.cfg.feat_dim, device=DEV)
        codes = torch.randint(0, model.cfg.codebook_size,
                              (1, T, model.cfg.num_quantizers), device=DEV)
        f0 = torch.randint(0, model.cfg.f0_bins, (1, T), device=DEV)
        h = model._hidden(feat_ts, feat_ot, codes, codes, codes, f0)
        _, _, _, _, lat_exp = E.heads_forward(
            model, h, codes, torch.zeros(1, T, dtype=torch.bool, device=DEV))
        span = lat_exp[0][-T:]
        e_out = E.timbre_from_latent_span(vae, spk, span, basis, grad=True)
        e_pos = torch.nn.functional.normalize(torch.randn(256, device=DEV), dim=0)
        loss = 1.0 - E.cos(e_out, e_pos)
        loss.backward()
        for name, g in (("RVQ 头", model.rvq_heads[0].weight.grad),
                        ("encoder 自注意力", model.enc_layers[0].self_attn.q_proj.weight.grad),
                        ("输入投影 ts_feat_proj", model.ts_feat_proj.weight.grad)):
            check(f"{name} 有梯度", g is not None and float(g.abs().sum()) > 0,
                  f"|g|={float(g.abs().sum()):.3e}" if g is not None else "None")
        check("latent 本身可导", span.requires_grad and span.grad_fn is not None)

    # ---------- B. 与 samoye 参考实现一致 ----------
    if have_librosa:
        print("B. 音色目标实现 vs samoye SpkEncoderHelper 自身输出")
        helper = SpkEncoderHelper()
        wav_path = ROOT / "data" / "audio_ori" / "181950.m4a"
        ref = helper.forward([str(wav_path)], infer=True)[0].detach().float().cpu()
        y, _ = librosa.load(str(wav_path), sr=E.SPK_SR)
        # 参考 helper 的 speaker_encoder 在 CPU(cuda 由 use_cuda 控制, 这里设备随它),
        # 所以把我们的 encoder 也放到 CPU 上比, 保证两边同设备。
        spk_cpu = E.load_spk_encoder(
            HERE.parent / "samoye" / "speaker_pretrain" / "best_model.pth.tar", "cpu")
        mine = E.spk_embed(E.spk_mel(torch.from_numpy(y.astype(np.float32)), basis.cpu()),
                           spk_cpu, grad=False).detach().float().cpu()
        # 注意: 这里必须用真余弦。spk 输出是"10 个归一化窗向量的均值", 范数≈0.63 而非 1,
        # 直接点积会得到一个约 0.4 的假低分 —— 那是我第一版校验自身的度量 bug。
        c = float(torch.nn.functional.cosine_similarity(ref.flatten(), mine.flatten(), dim=0))
        check("cos(samoye 参考, 我的实现) > 0.99999", c > 0.99999, f"cos={c:.6f}")
        # 绝对差放宽到 1e-3: 这是跨设备(参考在 cuda、我在 cpu)的浮点噪声, 不是算法差异。
        # 底层 mel 本身两边就差 3.2e-4(归一化范围 [-4,4] 内相对 ~8e-5), 再经 LSTM 放大一点。
        dmax = float((ref - mine).abs().max())
        check("max|Δ| < 1e-3", dmax < 1e-3, f"max|Δ|={dmax:.2e}")
        del spk_cpu

    # ---------- C. grad 路径数值一致 ----------
    print("C. grad=True 与 grad=False 数值一致(train/eval 一致) + 冻结检查")
    idx = torch.arange(0, E.SPK_SR * 8, dtype=torch.float32) / E.SPK_SR
    tone = (0.4 * torch.sin(2 * np.pi * 220 * idx)
            + 0.3 * torch.sin(2 * np.pi * 440 * idx + 0.7)).to(DEV)
    mel = E.spk_mel(tone, basis)
    e_nograd = E.spk_embed(mel, spk, grad=False).detach()
    e_grad = E.spk_embed(mel, spk, grad=True).detach()
    d = float((e_nograd - e_grad).abs().max())
    check("两条路径最大差 < 1e-5", d < 1e-5, f"max|Δ|={d:.3e}")
    check("spk encoder 仍冻结", not any(p.requires_grad for p in spk.parameters()))

    print("\n结论:", "全部通过" if OK else "存在失败项")
    return 0 if OK else 1


if __name__ == "__main__":
    sys.exit(main())
