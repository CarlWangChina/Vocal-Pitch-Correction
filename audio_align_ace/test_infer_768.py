#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""768 维模型(FSQ-only, feat 1538, 无 mel / f0 头)推理测试脚本。

环境: 本脚本跑在 **audio_edit env**(有 librosa/crepe/whisper/hubert, 无 diffusers)。
特征抽取(whisper/hubert/crepe)与模型 generate(纯 torch)都在这里跑, 得到反量化 latent,
再 shell 出去调 **acestep env** 的 vae_decode.py(diffusers)做 VAE 解码。

流程(真实环境测试: 输入"节奏+音准同时偏移" + 原始, 输出"节奏不对齐但音准正确"):
  1. 指定 ori 音频 -> crepe f0 csv -> rubberband --pitchmap 生成 outtune(跑调, 节奏不变)。
  2. rubberband --timemap 生成 timeshift(节奏偏移, 保音高) = 参考目标"节奏不对齐但音准正确"。
  3. 对 outtune 再 timeshift(同 seed) -> both(节奏+音准同时偏移)。
  4. 两路输入(original / both)一起切开头静音, 截前 30s。
  5. ts 槽喂 original(音准来源), ot 槽喂 both(节奏来源) -> model.generate -> latent.npy。
     (训练语义: feat_ts=timeshift 供音高, feat_ot=outtune 供节奏)
  6. shell 到 acestep: latent.npy -> VAE 解码 -> 48kHz 立体声 out.wav。
  7. 落盘参考音频(ori/both/timeshift/outtune, 48kHz 立体声, 同一 30s 窗口)。

用法:
    source /home/w-4090/miniconda3/etc/profile.d/conda.sh && conda activate audio_edit
    cd __PFROOT__/audio_align_ace
    python test_infer_768.py [--audio <ori.m4a>] [--gpu 0] [--seed 0] [--max-seconds 30]
"""
from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

_THREADS = os.environ.get("ALIGN_NUM_THREADS", "4")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, _THREADS)
torch.set_num_threads(int(_THREADS))

import test_align_common as common  # noqa: E402
common.add_paths()

from dataset_768 import build_feature  # noqa: E402  # 1538 维 [ppg,vec,f0,pd], 无 mel
from model_768 import FsqAlignConfig, FsqAlignModel  # noqa: E402
from samoye_feats import SamoyeExtractor  # noqa: E402

DEFAULT_CKPT = str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/models/audio_align_ace/ckpts/latest.pt"
DEFAULT_AUDIO = str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/data/audio_ori/181950.m4a"
DEFAULT_ACESTEP_PY = "/home/xiaoyu/anaconda3/envs/diffpitcher/bin/python"


def load_model(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mc = ck["config"]["model"]
    cfg = FsqAlignConfig(
        d_model=mc["d_model"], n_head=mc["n_head"],
        n_enc_layers=mc["n_enc_layers"], n_dec_layers=mc["n_dec_layers"],
        d_ff=mc["d_ff"], dropout=mc["dropout"],
        ppg_dim=mc["ppg_dim"], vec_dim=mc["vec_dim"],
        latent_dim=mc["latent_dim"], fsq_levels=mc["fsq_levels"],
        rope_base=mc["rope_base"], max_seq_len=mc["max_seq_len"],
        fsq_scale_path=mc["fsq_scale_path"],
    )
    model = FsqAlignModel(cfg).to(device).eval()
    model.load_state_dict(ck["model"])
    return model, ck.get("step", 0)


def main():
    p = argparse.ArgumentParser(description="768 维模型推理测试(audio_edit env)")
    p.add_argument("--audio", default=DEFAULT_AUDIO)
    p.add_argument("--ckpt", default=DEFAULT_CKPT)
    p.add_argument("--out-dir", default=None, help="默认 <audio 目录>/test_out_768")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-seconds", type=float, default=30.0)
    p.add_argument("--silence-thr", type=float, default=1e-3)
    p.add_argument("--root", default=str(common.DEFAULT_ROOT))
    p.add_argument("--acestep-python", default=DEFAULT_ACESTEP_PY)
    p.add_argument("--notch", nargs="?", const="250,500", default="250,500",
                   help="陷波去 250/500Hz 载波伪影(逗号分隔, 空串关闭)")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    log = logging.getLogger("test_768")

    device = f"cuda:{args.gpu}"
    audio = Path(args.audio)
    out_dir = Path(args.out_dir) if args.out_dir else audio.parent / "test_out_768"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = audio.stem
    log.info("audio=%s  out_dir=%s  gpu=%s  seed=%d", audio, out_dir, args.gpu, args.seed)

    log.info("加载模型: %s", args.ckpt)
    model, step = load_model(args.ckpt, device)
    log.info("模型 step=%d 加载完成", step)

    log.info("加载特征提取器(whisper/hubert/crepe)...")
    extractor = SamoyeExtractor(Path(args.root) / "samoye", device=device,
                                need=("ppg", "vec", "f0"))

    # ---- 1. 生成 f0 csv(从 ori) + outtune + timeshift + both ----
    f0_csv = out_dir / f"{stem}.f0.csv"
    outtune_m4a = out_dir / f"{stem}.outtune.m4a"       # 跑调(节奏不变)
    timeshift_m4a = out_dir / f"{stem}.timeshift.m4a"   # 节奏偏移(保音高) = 参考目标
    both_m4a = out_dir / f"{stem}.both.m4a"             # 节奏+音准同时偏移

    if not f0_csv.exists():
        log.info("抽 crepe f0 -> %s", f0_csv.name)
        wav16_ori_full = common.decode16(audio)
        f0, _pd = extractor.f0(wav16_ori_full)
        common.write_f0_csv(f0, f0_csv)
    else:
        log.info("复用已有 f0 csv: %s", f0_csv.name)

    if not outtune_m4a.exists():
        log.info("生成 outtune(跑调, 节奏不变): %s", outtune_m4a.name)
        common.gen_outtune(audio, f0_csv, outtune_m4a, seed=args.seed)
    else:
        log.info("复用已有 outtune: %s", outtune_m4a.name)

    if not timeshift_m4a.exists():
        log.info("生成 timeshift(节奏偏移, 保音高): %s", timeshift_m4a.name)
        common.gen_timeshift(audio, timeshift_m4a, seed=args.seed)
    else:
        log.info("复用已有 timeshift: %s", timeshift_m4a.name)

    if not both_m4a.exists():
        log.info("生成 both(节奏+音准同时偏移 = timeshift(outtune)): %s", both_m4a.name)
        common.gen_timeshift(outtune_m4a, both_m4a, seed=args.seed)  # 同 seed -> 与 timeshift 节奏一致
    else:
        log.info("复用已有 both: %s", both_m4a.name)

    # ---- 2. 解码两路输入(original / both) 并切静音 + 截 30s ----
    log.info("解码 original/both -> 16k mono")
    wav16_ori = common.decode16(audio)
    wav16_both = common.decode16(both_m4a)

    trim_s = common.leading_silence_seconds(wav16_ori, wav16_both, common.SR16, args.silence_thr)
    off16 = int(trim_s * common.SR16)
    log.info("开头静音 %.2fs, 裁掉 %d 采样", trim_s, off16)
    wav16_ori = wav16_ori[off16:]
    wav16_both = wav16_both[off16:]

    n16 = int(args.max_seconds * common.SR16)
    wav16_ori = wav16_ori[:n16]
    wav16_both = wav16_both[:n16]

    # ---- 3. 抽特征 -> 25Hz 网格 ----
    # 训练语义: feat_ts(timeshift, 音高正确) 供音高, feat_ot(outtune, 节奏正确) 供节奏。
    # 真实环境测试(输出"节奏不对齐但音准正确"): ts 槽喂 original(音准来源), ot 槽喂 both(节奏来源)。
    def feats(wav16):
        f0, pd = extractor.f0(wav16)
        return {"ppg": extractor.ppg(wav16), "vec": extractor.vec(wav16),
                "f0": f0, "pd": pd}

    log.info("抽取 ppg/vec/f0/pd 特征")
    ori_feat = feats(wav16_ori)     # -> ts 槽(音准来源)
    both_feat = feats(wav16_both)   # -> ot 槽(节奏来源)

    T_50 = min(len(ori_feat["ppg"]), len(both_feat["ppg"]))
    T = T_50 // 2
    feat_ts = build_feature(ori_feat, T)    # original 进 ts 槽
    feat_ot = build_feature(both_feat, T)   # both 进 ot 槽
    log.info("对齐到 25Hz 网格: %d 帧 (%.2fs)", T, T / 25.0)

    feat_ts_t = torch.from_numpy(feat_ts).float().unsqueeze(0).to(device)
    feat_ot_t = torch.from_numpy(feat_ot).float().unsqueeze(0).to(device)

    # ---- 4. 自回归采样 -> 反量化 latent ----
    log.info("自回归采样 %d 帧 FSQ 码...", T)
    with torch.no_grad():
        latent = model.generate(feat_ts_t, feat_ot_t)[-1][0].cpu()  # (T, 64)

    latent_path = out_dir / f"{stem}.latent.npy"
    np.save(latent_path, latent.numpy().astype(np.float32))
    log.info("latent 已存: %s", latent_path)

    # ---- 5. shell 到 acestep 做 VAE 解码 ----
    out_wav = out_dir / f"{stem}.out.wav"
    vd = Path(__file__).resolve().parent / "vae_decode.py"
    cmd = [args.acestep_python, str(vd), "--latent", str(latent_path),
           "--out", str(out_wav), "--gpu", str(args.gpu)]
    if args.notch:
        cmd += ["--notch", args.notch]
    log.info("shell 到 acestep 做 VAE 解码: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)

    # ---- 6. 参考音频(48k 立体声, 同一 30s 窗口) ----
    # timeshift = 理想输出"节奏不对齐但音准正确"(节奏 R1 + 音准 P0); out.wav 应与它最接近。
    off48 = int(trim_s * common.SR48)
    n48 = int(args.max_seconds * common.SR48)
    for name, src in (("ori", audio), ("both", both_m4a),
                      ("timeshift", timeshift_m4a), ("outtune", outtune_m4a)):
        ref = common.decode48_stereo(src)[:, off48:off48 + n48]
        common.save_wav(out_dir / f"{stem}.{name}_ref.wav", ref, common.SR48)
        log.info("参考 %s: %s (%.2fs)", name, out_dir / f"{stem}.{name}_ref.wav",
                 ref.shape[-1] / common.SR48)

    log.info("完成。输出目录: %s", out_dir)


if __name__ == "__main__":
    main()
