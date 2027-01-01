#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RVQ 模型(audio_align_ace_rvq)推理测试脚本, 两种用法。

与 FSQ 版 test_infer_melf0.py 同一套流程(真实环境测试: ts 槽喂 original 供音准,
ot 槽喂 both 供节奏), 差别: RVQ 的 generate() 额外需要两路输入的 RVQ 码 ——
audio_edit env 没有 diffusers, 编码 shell 到 acestep env 的 rvq_encode_cli.py,
VAE 解码 shell 到 vae_decode.py。

用法 A(两路给定音频):
    python test_infer_rvq.py --audio A.m4a --audio2 B.m4a [--out-dir DIR] [--gpu 0]
    裁掉两路开头的静音(RMS 阈值), 对齐到同一窗口; 输出 = 模型对齐结果
    (RVQ 码反量化 latent -> 48kHz wav)。audio2 缺省 = original(同一路, 退化为
    "对齐自己")。

用法 B(随机节奏 + 随机 f0 扰动, 只给 --audio):
    python test_infer_rvq.py --audio X.m4a [--seed 0] [--max-seconds 30]
    自动生成 outtune(随机跑调, 保节奏) + both(= timeshift(outtune), 节奏+音准
    同时偏移, 与训练数据处理完全一致, 同 seed 使节奏与 timeshift 一致), 然后
    ts 槽喂 original(音准来源) / ot 槽喂 both(节奏来源) -> 输出"不跑调, 但节奏
    和原音频不一致"的音频(= 训练目标 timeshift 的语义)。

环境: 主脚本跑 **audio_edit env**(librosa/crepe/whisper/hubert, 无 diffusers);
rubberband 生成失真音频用 common.gen_outtune/gen_timeshift(与训练 pipeline 一致)。

产物(全部在 --out-dir, 默认 <audio 目录>/test_out_rvq):
    {stem}.f0.csv                  crepe f0(100Hz, 用法 B 生成 outtune 的输入)
    {stem}.outtune.m4a             跑调(节奏不变)
    {stem}.both.m4a                节奏+音准同时偏移(模型输入)
    {stem}.latent.npy              模型输出 latent (T,64)
    {stem}.out.wav                 模型输出音频(48k 立体声; 用法 A/B 共用)
    {stem}.{name}_ref.wav          参考: ori/both/timeshift/outtune(用法 B), ori(用法 A)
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

_RVQ_DIR = Path(__file__).resolve().parent
_ACE_DIR = _RVQ_DIR.parent / "audio_align_ace"
sys.path.insert(0, str(_RVQ_DIR))
sys.path.insert(0, str(_ACE_DIR))

import test_align_common as common  # noqa: E402
common.add_paths()
sys.path.insert(0, str(_RVQ_DIR))   # add_paths 把 ace 插回最前, 必须重新置顶(rvq 目录)

import dataset as _ds  # noqa: E402
import model as _md  # noqa: E402
from dataset import build_feature  # noqa: E402  # 1638 维 [ppg,vec,f0,pd,mel]
from model import RvqAlignConfig, RvqAlignModel  # noqa: E402
from samoye_feats import SamoyeExtractor  # noqa: E402

assert "ace_rvq" in _md.__file__, f"model 解析错: {_md.__file__}"

assert "ace_rvq" in _ds.__file__, f"dataset 解析错: {_ds.__file__}"

DEFAULT_CKPT = str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/models/audio_align_ace_rvq/ckpts_phase2/latest.pt"
DEFAULT_AUDIO = str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/data/audio_ori/181950.m4a"
DEFAULT_ACESTEP_PY = "/home/xiaoyu/anaconda3/envs/diffpitcher/bin/python"


def load_model(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mc = ck["config"]["model"]
    cfg = RvqAlignConfig(
        d_model=mc["d_model"], n_head=mc["n_head"],
        n_enc_layers=mc["n_enc_layers"], n_dec_layers=mc["n_dec_layers"],
        d_ff=mc["d_ff"], dropout=mc["dropout"],
        ppg_dim=mc["ppg_dim"], vec_dim=mc["vec_dim"],
        mel_dim=mc["mel_dim"], latent_dim=mc["latent_dim"],
        num_quantizers=mc["num_quantizers"], codebook_size=mc["codebook_size"],
        f0_bins=mc["f0_bins"], rope_base=mc["rope_base"], max_seq_len=mc["max_seq_len"],
        rvq_codebook_path=mc["rvq_codebook_path"],
    )
    model = RvqAlignModel(cfg).to(device).eval()
    model.load_state_dict(ck["model"])
    return model, ck.get("step", 0)


def main():
    p = argparse.ArgumentParser(description="RVQ 模型推理测试(audio_edit env)")
    p.add_argument("--audio", default=DEFAULT_AUDIO)
    p.add_argument("--audio2", default=None,
                   help="用法 A: 第二路输入(缺省 = original)")
    p.add_argument("--ckpt", default=DEFAULT_CKPT)
    p.add_argument("--out-dir", default=None, help="默认 <audio 目录>/test_out_rvq")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-seconds", type=float, default=30.0)
    p.add_argument("--silence-thr", type=float, default=1e-3)
    p.add_argument("--root", default=str(common.DEFAULT_ROOT))
    p.add_argument("--acestep-python", default=DEFAULT_ACESTEP_PY)
    p.add_argument("--readout", default="proj", choices=["hard", "soft", "proj"],
                   help="最终 latent 读出(默认 proj = soft + 投影回码本)")
    p.add_argument("--notch", nargs="?", const="250,500", default="250,500",
                   help="陷波去 250/500Hz 载波伪影(逗号分隔, 空串关闭)")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    log = logging.getLogger("test_rvq")

    device = f"cuda:{args.gpu}"
    audio = Path(args.audio)
    audio2 = Path(args.audio2) if args.audio2 else audio
    out_dir = Path(args.out_dir) if args.out_dir else audio.parent / "test_out_rvq"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = audio.stem
    log.info("audio=%s  audio2=%s  out_dir=%s  gpu=%s  seed=%d  readout=%s",
             audio, audio2, out_dir, args.gpu, args.seed, args.readout)

    log.info("加载模型: %s", args.ckpt)
    model, step = load_model(args.ckpt, device)
    log.info("模型 step=%d 加载完成", step)

    log.info("加载特征提取器(whisper/hubert/crepe)...")
    extractor = SamoyeExtractor(Path(args.root) / "samoye", device=device,
                                need=("ppg", "vec", "f0"))

    # ---- 1. 失真音频(用法 B) ----
    f0_csv = out_dir / f"{stem}.f0.csv"
    outtune_m4a = out_dir / f"{stem}.outtune.m4a"       # 随机跑调(节奏不变)
    timeshift_m4a = out_dir / f"{stem}.timeshift.m4a"   # 理想输出 = 节奏偏移(保音高)
    both_m4a = out_dir / f"{stem}.both.m4a"             # 节奏+音准同时偏移(模型输入)

    mode_b = audio2 == audio
    if mode_b:
        if not f0_csv.exists():
            log.info("抽 crepe f0 -> %s", f0_csv.name)
            wav16_full = common.decode16(audio)
            f0, _pd = extractor.f0(wav16_full)
            common.write_f0_csv(f0, f0_csv)
        else:
            log.info("复用已有 f0 csv: %s", f0_csv.name)
        if not outtune_m4a.exists():
            log.info("生成 outtune(随机跑调, 节奏不变): %s", outtune_m4a.name)
            common.gen_outtune(audio, f0_csv, outtune_m4a, seed=args.seed)
        else:
            log.info("复用已有 outtune: %s", outtune_m4a.name)
        if not both_m4a.exists():
            log.info("生成 both(节奏+音准同时偏移 = timeshift(outtune), 同 seed): %s",
                     both_m4a.name)
            common.gen_timeshift(outtune_m4a, both_m4a, seed=args.seed)
        else:
            log.info("复用已有 both: %s", both_m4a.name)
        if not timeshift_m4a.exists():
            # both = timeshift(outtune, seed); 同 seed 时 both 与"直接对 original 跑
            # timeshift"的节奏序列相同(训练 pipeline 的设计), 这里另生成一份作参考音频。
            log.info("生成 timeshift(参考: 节奏偏移保音高): %s", timeshift_m4a.name)
            common.gen_timeshift(audio, timeshift_m4a, seed=args.seed)
        else:
            log.info("复用已有 timeshift: %s", timeshift_m4a.name)
        # 用法 B 的 ot 槽 = both, 不是 original! (原实现漏了这行, 两路都喂 original
        # -> 模型只是"对齐自己", 输出节奏自然跟 original, 见 test_infer_melf0.py:136)
        audio2 = both_m4a

    # ---- 2. 解码两路输入并切静音 + 截 30s ----
    log.info("解码 original/输入2 -> 16k mono")
    wav16_ori = common.decode16(audio)
    wav16_in2 = common.decode16(audio2)

    trim_s = common.leading_silence_seconds(wav16_ori, wav16_in2, common.SR16, args.silence_thr)
    off16 = int(trim_s * common.SR16)
    log.info("开头静音 %.2fs, 裁掉 %d 采样", trim_s, off16)
    wav16_ori = wav16_ori[off16:]
    wav16_in2 = wav16_in2[off16:]

    n16 = int(args.max_seconds * common.SR16)
    wav16_ori = wav16_ori[:n16]
    wav16_in2 = wav16_in2[:n16]

    # ---- 3. 抽特征 -> 25Hz 网格 ----
    def feats(wav16):
        f0, pd = extractor.f0(wav16)
        return {"ppg": extractor.ppg(wav16), "vec": extractor.vec(wav16),
                "f0": f0, "pd": pd, "mel": common.log_mel_np(wav16)}

    log.info("抽取 ppg/vec/f0/pd/mel 特征")
    ori_feat = feats(wav16_ori)     # -> ts 槽(音准来源)
    in2_feat = feats(wav16_in2)     # -> ot 槽(节奏来源)

    T_50 = min(len(ori_feat["ppg"]), len(in2_feat["ppg"]))
    T = T_50 // 2
    feat_ts = build_feature(ori_feat, T)    # original 进 ts 槽
    feat_ot = build_feature(in2_feat, T)    # audio2 进 ot 槽
    log.info("对齐到 25Hz 网格: %d 帧 (%.2fs)", T, T / 25.0)

    # ---- 4. shell 到 acestep: 编两路输入的 RVQ 码 ----
    # RVQ 的 encoder 输入需要 codes_ts/codes_ot(与特征同窗)。audio_edit env 没有
    # diffusers, 编码在 acestep env 做(同一 start-sec/max-seconds 保证同窗)。
    codes_ts_path = out_dir / f"{stem}.codes_ts.npy"
    codes_ot_path = out_dir / f"{stem}.codes_ot.npy"
    lat_ts_path = out_dir / f"{stem}.lat_ts.npy"
    lat_ot_path = out_dir / f"{stem}.lat_ot.npy"
    enc_cli = _RVQ_DIR / "rvq_encode_cli.py"
    enc_cmd = [args.acestep_python, str(enc_cli),
               "--audio", str(audio), "--out-lat", str(lat_ts_path),
               "--out-codes", str(codes_ts_path),
               "--start-sec", f"{trim_s:.4f}", "--max-seconds", f"{args.max_seconds:.4f}",
               "--gpu", str(args.gpu)]
    log.info("shell 到 acestep 编 ts 路 RVQ 码: %s", " ".join(enc_cmd))
    subprocess.run(enc_cmd, check=True)

    enc_cmd2 = [args.acestep_python, str(enc_cli),
                "--audio", str(audio2), "--out-lat", str(lat_ot_path),
                "--out-codes", str(codes_ot_path),
                "--start-sec", f"{trim_s:.4f}", "--max-seconds", f"{args.max_seconds:.4f}",
                "--gpu", str(args.gpu)]
    log.info("shell 到 acestep 编 ot 路 RVQ 码: %s", " ".join(enc_cmd2))
    subprocess.run(enc_cmd2, check=True)

    # rvq_encode 存的是 (Q,T), 模型要 (B,T,Q): 转置再补 batch 维
    codes_ts = torch.from_numpy(np.load(codes_ts_path)).long().t().unsqueeze(0).to(device)  # (1,T,Q)
    codes_ot = torch.from_numpy(np.load(codes_ot_path)).long().t().unsqueeze(0).to(device)
    codes_ts = codes_ts[:, :T]
    codes_ot = codes_ot[:, :T]

    feat_ts_t = torch.from_numpy(feat_ts).float().unsqueeze(0).to(device)
    feat_ot_t = torch.from_numpy(feat_ot).float().unsqueeze(0).to(device)

    # ---- 5. 自回归采样 -> 反量化 latent ----
    log.info("自回归采样 %d 帧 RVQ 码(readout=%s)...", T, args.readout)
    with torch.no_grad():
        codes, f0_bins, latent = model.generate(feat_ts_t, feat_ot_t, codes_ts, codes_ot,
                                                readout=args.readout)
    log.info("f0 自由运行命中率(全帧): %.3f", float((f0_bins[0] > 0).float().mean()))

    latent_path = out_dir / f"{stem}.latent.npy"
    np.save(latent_path, latent[0].cpu().numpy().astype(np.float32))
    log.info("latent 已存: %s", latent_path)

    # ---- 6. shell 到 acestep: VAE 解码 -> wav ----
    out_wav = out_dir / f"{stem}.out.wav"
    vd = _ACE_DIR / "vae_decode.py"
    cmd = [args.acestep_python, str(vd), "--latent", str(latent_path),
           "--out", str(out_wav), "--gpu", str(args.gpu)]
    if args.notch:
        cmd += ["--notch", args.notch]
    log.info("shell 到 acestep 做 VAE 解码: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)

    # ---- 7. 参考音频(48k 立体声, 同一窗口) ----
    off48 = int(trim_s * common.SR48)
    n48 = int(args.max_seconds * common.SR48)
    refs = [("ori", audio), (("both" if mode_b else "in2"), audio2)]
    if mode_b:
        refs += [("timeshift", timeshift_m4a), ("outtune", outtune_m4a)]
    for name, src in refs:
        ref = common.decode48_stereo(src)[:, off48:off48 + n48]
        common.save_wav(out_dir / f"{stem}.{name}_ref.wav", ref, common.SR48)
        log.info("参考 %s: %s (%.2fs)", name, out_dir / f"{stem}.{name}_ref.wav",
                 ref.shape[-1] / common.SR48)

    log.info("完成。输出目录: %s", out_dir)


if __name__ == "__main__":
    main()
