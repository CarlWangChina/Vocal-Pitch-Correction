#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""端到端 pipeline: 用户音频 + 输出参考音频 -> 对齐修正后的音频 + f0。

需求逐条对应:
  1) "把参考音频用 samoye 替换为用户音频的音色"
     samoye SVC: 内容源 = 参考音频 B, 音色(spk) = 用户音频 A -> B_svc
     (SVC 的 spk 只做音色编码, 与跑调无关, 所以 A 跑调不影响音色)
  2) "用户音频占据跑调音频的位置, 参考音频(转换过的)占据时间偏移音频的位置"
     ot 槽(= 训练时 outtune 的位置: 节奏来源)   <- 用户音频 A
     ts 槽(= 训练时 timeshift 的位置: 音准来源) <- B_svc
     输出 = ot 槽的节奏 + ts 槽的音准 —— 即"用户唱的节奏 + 参考音频的音准"。
  3) "可以设置每个窗口大小、窗口重叠大小"
     --window-sec / --overlap-sec: 25Hz 网格上滑窗自回归 generate,
     重叠区用交叉淡入权重加权平均 latent 拼接。

环境: 主脚本跑 **audio_edit** env (whisper/hubert/crepe/librosa);
RVQ 编码与 VAE 解码 shell 到 **acestep** env (VAE 依赖 diffusers)。

用法:
    python pipeline_align_svc.py \
        --user-audio A.m4a --ref-audio B.m4a \
        --out-audio out.wav --out-f0 out.f0.csv \
        [--window-sec 30] [--overlap-sec 5] [--gpu 0]
"""
from __future__ import annotations

import argparse
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

_THREADS = os.environ.get("ALIGN_NUM_THREADS", "4")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, _THREADS)
torch.set_num_threads(int(_THREADS))

_RVQ_DIR = Path(__file__).resolve().parent                      # audio_align_ace_rvq
_ROOT = _RVQ_DIR.parent                                         # audio_edit
_ACE_DIR = _ROOT / "audio_align_ace"
_PREPROC = _ROOT / "script" / "data_preprocess"
_PREPROC_ALIGN = _PREPROC / "audio_align"
for _p in (_RVQ_DIR, _ACE_DIR, _PREPROC, _PREPROC_ALIGN):
    sys.path.insert(0, str(_p))

import test_align_common as common  # noqa: E402
common.add_paths()
# add_paths 会把 ace 目录插到最前, 必须把 rvq/预处理目录重新置顶,
# 否则 `import model` / `import dataset` 会拿到 audio_align_ace 下的同名模块。
for _p in (_RVQ_DIR, _PREPROC, _PREPROC_ALIGN):
    sys.path.insert(0, str(_p))

import dataset as _ds            # noqa: E402
import model as _md              # noqa: E402
from dataset import build_feature, F0_MIN, F0_MAX, N_F0_BINS  # noqa: E402
from model import RvqAlignConfig, RvqAlignModel               # noqa: E402
from samoye_feats import SamoyeExtractor                      # noqa: E402
import audio_convert as ac                                    # noqa: E402

assert "ace_rvq" in _md.__file__, f"model 解析错: {_md.__file__}"
assert "ace_rvq" in _ds.__file__, f"dataset 解析错: {_ds.__file__}"
for _p in (_RVQ_DIR, _PREPROC, _PREPROC_ALIGN):
    sys.path.insert(0, str(_p))

SR16 = 16000
SR48 = 48000
MODEL_RATE = 25.0
DEFAULT_ACESTEP_PY = "/home/xiaoyu/anaconda3/envs/diffpitcher/bin/python"
DEFAULT_CKPT = str(_ROOT / "models" / "audio_align_ace_rvq" / "ckpts_phase3" / "latest.pt")
DEFAULT_CODEBOOK = str(_RVQ_DIR / "rvq_codebook.npy")


# --------------------------------------------------------------------------- #
# shell 工具
# --------------------------------------------------------------------------- #
def run(cmd, log, **kw):
    log.info("$ %s", " ".join(str(c) for c in cmd))
    return subprocess.run([str(c) for c in cmd], check=True, **kw)


def to_wav16(src, dst, log):
    """任意音频 -> 16kHz 单声道 wav(与 samoye 各路特征提取器的期望一致)。"""
    run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn",
         "-ac", "1", "-ar", str(SR16), "-c:a", "pcm_s16le", str(dst)], log)
    return dst


# --------------------------------------------------------------------------- #
# 加载 RVQ 对齐模型
# --------------------------------------------------------------------------- #
def load_align_model(ckpt_path, device, log):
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
    log.info("对齐模型已加载: %s (step %s) latent_dim=%d",
             ckpt_path, ck.get("step"), mc["latent_dim"])
    return model, mc["latent_dim"]


# --------------------------------------------------------------------------- #
# 第 1 步: samoye SVC —— 参考音频的内容 + 用户音频的音色
# --------------------------------------------------------------------------- #
def svc_convert(a16, b16, out_wav, args, log):
    ac.DEVICE = torch.device(f"cuda:{args.gpu}")
    ns = SimpleNamespace(config=args.svc_config, model=args.svc_model,
                         whisper_ckpt=args.svc_whisper, hubert_ckpt=args.svc_hubert,
                         spk_encoder="inner")
    log.info("加载 samoye SVC 模型(svc/whisper/hubert 常驻显存)...")
    models = ac.load_models(ns)

    # 音色参考 = 用户音频。跑调不影响音色编码, 且截前 N 秒足够且更省显存。
    spk_wav = Path(a16)
    if args.spk_seconds and args.spk_seconds > 0:
        spk_wav = Path(out_wav).parent / "_spk_ref.wav"
        run(["ffmpeg", "-y", "-v", "error", "-i", str(a16), "-vn",
             "-t", f"{args.spk_seconds:.3f}", "-ac", "1", "-ar", str(SR16),
             "-c:a", "pcm_s16le", str(spk_wav)], log)
    log.info("音色参考(用户音频前 %.1fs): %s", args.spk_seconds, spk_wav)

    log.info("提取内容特征(来自参考音频): ppg/vec/f0")
    ppg = ac.extract_ppg(models["whisper"], str(b16))
    vec = ac.extract_vec(models["hubert"], str(b16))
    f0 = ac.extract_pitch(str(b16))
    if ppg.shape[0] == 0 or vec.shape[0] == 0 or f0.shape[0] == 0:
        raise RuntimeError(f"内容特征为空: ppg={ppg.shape} vec={vec.shape} f0={f0.shape}")
    log.info("内容特征: ppg=%s vec=%s f0=%s", ppg.shape, vec.shape, f0.shape)

    ppg_t = torch.FloatTensor(np.repeat(ppg, 2, 0))
    vec_t = torch.FloatTensor(np.repeat(vec, 2, 0))
    pit_t = torch.FloatTensor(f0)

    log.info("SVC 推理(内容=参考音频, 音色=用户音频)...")
    out = ac.svc_infer(models["model"], [str(spk_wav)], pit_t, ppg_t, vec_t,
                       models["hp"], ac.DEVICE)
    sr = int(models["hp"].data.sampling_rate)
    pcm = np.clip(np.asarray(out), -1.0, 1.0)
    from scipy.io.wavfile import write as wavwrite
    out_wav = Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    wavwrite(str(out_wav), sr, (pcm * 32767.0).astype(np.int16))
    log.info("SVC 输出: %s (%.2fs @%dHz)", out_wav, len(pcm) / sr, sr)

    del models
    torch.cuda.empty_cache()
    return out_wav


# --------------------------------------------------------------------------- #
# 特征提取 -> 25Hz 网格
# --------------------------------------------------------------------------- #
def extract_feats(extractor, wav16):
    f0, pd = extractor.f0(wav16)
    return {"ppg": extractor.ppg(wav16), "vec": extractor.vec(wav16),
            "f0": f0, "pd": pd, "mel": common.log_mel_np(wav16)}


# --------------------------------------------------------------------------- #
# RVQ 编码 / VAE 解码 (acestep env)
# --------------------------------------------------------------------------- #
def rvq_encode(py, audio, out_lat, out_codes, start, maxsec, gpu, codebook, log, dry=False):
    cmd = [py, str(_RVQ_DIR / "rvq_encode_cli.py"), "--audio", str(audio),
           "--out-lat", str(out_lat), "--out-codes", str(out_codes),
           "--start-sec", f"{start:.4f}", "--max-seconds", f"{maxsec:.4f}",
           "--gpu", str(gpu)]
    if codebook:
        cmd += ["--codebook", str(codebook)]
    if dry:
        log.info("[dry-run] %s", " ".join(str(c) for c in cmd))
        return
    run(cmd, log)


def vae_decode(py, latent, out, gpu, notch, log, dry=False):
    cmd = [py, str(_ACE_DIR / "vae_decode.py"), "--latent", str(latent),
           "--out", str(out), "--gpu", str(gpu)]
    if notch:
        cmd += ["--notch", notch]
    if dry:
        log.info("[dry-run] %s", " ".join(str(c) for c in cmd))
        return
    run(cmd, log)


# --------------------------------------------------------------------------- #
# 滑窗自回归 + 重叠交叉淡入拼接
# --------------------------------------------------------------------------- #
def window_starts(T, win, ov):
    """覆盖 [0,T) 的窗口起点列表, 步距恒为 win-ov。

    起点上界取 T-ov(而不是 T-win): 这样"至少重叠 ov 帧"始终成立, 且最后一窗
    恰好以 T 结尾。用 T-win 会在曲尾退化出一个与前窗几乎不重叠的碎窗。
    """
    if T <= win:
        return [0]
    step = max(1, win - ov)
    return list(range(0, max(1, T - ov), step)) or [0]


def sliding_generate(model, feat_ts, feat_ot, codes_ts, codes_ot, T, win, ov,
                     latent_dim, readout, device, log):
    """逐窗 generate; 重叠区按交叉淡入权重加权平均 latent, f0 取权重最大的窗。"""
    starts = window_starts(T, win, ov)
    log.info("滑窗: T=%d 帧(%.2fs) 窗=%d 帧(%.1fs) 重叠=%d 帧(%.1fs) -> %d 个窗",
             T, T / MODEL_RATE, win, win / MODEL_RATE, ov, ov / MODEL_RATE, len(starts))

    acc = np.zeros((T, latent_dim), dtype=np.float64)
    wsum = np.zeros(T, dtype=np.float64)
    f0_out = np.zeros(T, dtype=np.int64)
    wbest = np.zeros(T, dtype=np.float64)
    hits = []

    for i, s in enumerate(starts):
        e = min(s + win, T)
        n = e - s
        if n <= 0:
            continue
        with torch.no_grad():
            _codes, f0b, lat = model.generate(
                torch.from_numpy(feat_ts[s:e]).float().unsqueeze(0).to(device),
                torch.from_numpy(feat_ot[s:e]).float().unsqueeze(0).to(device),
                torch.from_numpy(codes_ts[s:e]).long().unsqueeze(0).to(device),
                torch.from_numpy(codes_ot[s:e]).long().unsqueeze(0).to(device),
                readout=readout,
            )
        lat_np = lat[0].cpu().numpy().astype(np.float64)
        f0_np = f0b[0].cpu().numpy().astype(np.int64)

        # 交叉淡入: 首窗不淡入、末窗不淡出, 否则两端权重恒为 0
        w = np.ones(n, dtype=np.float64)
        k = min(ov, n // 2)
        if i > 0 and k > 0:
            w[:k] = np.linspace(0.0, 1.0, k, endpoint=False)
        if e < T and k > 0:
            w[-k:] = np.linspace(1.0, 0.0, k, endpoint=False)

        acc[s:e] += lat_np * w[:, None]
        wsum[s:e] += w
        prev = wbest[s:e]
        upd = w > prev
        seg = f0_out[s:e]
        seg[upd] = f0_np[upd]
        wbest[s:e] = np.maximum(prev, w)

        voiced = float((f0_np > 0).mean())
        hits.append(voiced)
        log.info("  窗 %d/%d: [%d,%d) %d 帧  voiced=%.3f", i + 1, len(starts), s, e, n, voiced)

    wsum = np.maximum(wsum, 1e-8)
    latent = (acc / wsum[:, None]).astype(np.float32)
    log.info("拼接完成: latent %s, 平均 voiced=%.3f", latent.shape,
             float(np.mean(hits)) if hits else 0.0)
    return latent, f0_out


# --------------------------------------------------------------------------- #
# f0 bins -> Hz -> samoye csv
# --------------------------------------------------------------------------- #
def bins_to_hz(bins):
    """f0 bin(0=unvoiced, 1..N) -> Hz, 取该 bin 的 log2 中点。"""
    hz = np.zeros(len(bins), dtype=np.float32)
    v = bins > 0
    if v.any():
        lo, hi = float(np.log2(F0_MIN)), float(np.log2(F0_MAX))
        u = (bins[v].astype(np.float64) - 1.0 + 0.5) / float(N_F0_BINS)
        hz[v] = (2.0 ** (lo + u * (hi - lo))).astype(np.float32)
    return hz


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser(
        description="用户音频 + 输出参考音频 -> 对齐修正音频 + f0 (samoye SVC + RVQ 对齐模型)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    # 需求指定的四个路径
    p.add_argument("--user-audio", required=True, help="用户音频(跑调; 提供节奏 -> ot 槽)")
    p.add_argument("--ref-audio", required=True, help="输出参考音频(提供音准 -> ts 槽, 先做 SVC 换音色)")
    p.add_argument("--out-audio", required=True, help="输出音频路径(非 .wav 会用 ffmpeg 转 AAC)")
    p.add_argument("--out-f0", required=True, help="输出 f0 路径(samoye csv 格式, 100Hz)")

    # 窗口(需求 3)
    p.add_argument("--window-sec", type=float, default=30.0,
                   help="每个窗口大小(秒); 25Hz 网格, 30s = 750 帧(= 训练 chunk)")
    p.add_argument("--overlap-sec", type=float, default=5.0,
                   help="相邻窗口重叠大小(秒); 重叠区 latent 交叉淡入拼接")

    # 模型
    p.add_argument("--ckpt", default=DEFAULT_CKPT, help="RVQ 对齐模型 checkpoint")
    p.add_argument("--codebook", default=DEFAULT_CODEBOOK, help="RVQ 码本 npy")
    p.add_argument("--readout", default="proj", choices=["hard", "soft", "proj"],
                   help="latent 读出(proj = soft + 投影回码本, 实测余弦最好)")
    p.add_argument("--gpu", type=int, default=0, help="使用的 GPU(项目约定 GPU0 给推理)")

    # 长度/对齐
    p.add_argument("--start-sec", type=float, default=0.0,
                   help="跳过两路开头 N 秒(定位到歌曲某段; 0=从头)")
    p.add_argument("--max-seconds", type=float, default=0.0, help="只处理前 N 秒(0=整首)")
    p.add_argument("--silence-thr", type=float, default=1e-3,
                   help="开头静音判定 RMS 阈值, 两路一起裁掉")
    p.add_argument("--no-trim-silence", dest="trim_silence", action="store_false",
                   help="不裁开头静音(默认裁)")
    p.add_argument("--align-mode", default="truncate", choices=["truncate", "pad"],
                   help="两路长度不一致: truncate=按短的截断, pad=按长的末尾补零")

    # SVC
    p.add_argument("--no-svc", action="store_true",
                   help="跳过 SVC(直接把 --ref-audio 当 ts 槽输入; 用于对比/调试)")
    p.add_argument("--spk-seconds", type=float, default=30.0,
                   help="用用户音频前 N 秒做音色参考(0=整段)")
    p.add_argument("--svc-config", default=str(_ROOT / "samoye" / "configs" / "sovits_spk_1700h.yaml"))
    p.add_argument("--svc-model", default=str(_ROOT / "samoye" / "vits_pretrain" / "sovits_spk_1700h_0020.pt"))
    p.add_argument("--svc-whisper", default=str(_ROOT / "samoye" / "whisper_pretrain" / "large-v2.pt"))
    p.add_argument("--svc-hubert", default=str(_ROOT / "samoye" / "hubert_pretrain" / "hubert-soft-0d54a1f4.pt"))

    # 杂项
    p.add_argument("--work-dir", default=None, help="中间产物目录(默认临时目录)")
    p.add_argument("--keep-work", action="store_true", help="保留中间产物")
    p.add_argument("--notch", nargs="?", const="250,500", default="250,500",
                   help="VAE 解码陷波去载波(逗号分隔 Hz; 空串关闭)")
    p.add_argument("--acestep-python", default=DEFAULT_ACESTEP_PY)
    p.add_argument("--dry-run", action="store_true", help="只打印将执行的命令")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    log = logging.getLogger("pipeline_align_svc")
    for noisy in ("numba", "numba.core", "librosa", "matplotlib", "urllib3", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    a_in, b_in = Path(args.user_audio), Path(args.ref_audio)
    for f in (a_in, b_in):
        if not f.is_file():
            raise SystemExit(f"音频不存在: {f}")
    if args.overlap_sec >= args.window_sec:
        raise SystemExit(f"--overlap-sec({args.overlap_sec}) 必须小于 --window-sec({args.window_sec})")

    device = f"cuda:{args.gpu}"
    win = max(1, int(round(args.window_sec * MODEL_RATE)))
    ov = max(0, int(round(args.overlap_sec * MODEL_RATE)))

    work = Path(args.work_dir) if args.work_dir else Path(tempfile.mkdtemp(prefix="pipeline_align_"))
    work.mkdir(parents=True, exist_ok=True)
    log.info("=" * 70)
    log.info("用户音频 : %s", a_in)
    log.info("参考音频 : %s", b_in)
    log.info("输出音频 : %s", args.out_audio)
    log.info("输出 f0  : %s", args.out_f0)
    log.info("窗口/重叠: %.1fs(%d帧) / %.1fs(%d帧)  设备=%s  readout=%s",
             args.window_sec, win, args.overlap_sec, ov, device, args.readout)
    log.info("槽位映射 : 用户音频 -> ot(跑调/节奏)  SVC后参考音频 -> ts(时间偏移/音准)")
    log.info("中间目录 : %s", work)
    log.info("=" * 70)

    # ---- 1. 统一解码到 16kHz 单声道 ----
    a16 = to_wav16(a_in, work / "user.16k.wav", log)
    b16 = to_wav16(b_in, work / "ref.16k.wav", log)

    # ---- 2. SVC: 参考音频内容 + 用户音频音色 -> B_svc ----
    b_svc_wav = work / "ref.svc.wav"
    if args.no_svc:
        log.warning("--no-svc: 跳过音色替换, 直接用参考音频作为 ts 槽输入")
        b_svc_wav = b16
    elif b_svc_wav.exists():
        log.info("复用已有 SVC 输出: %s", b_svc_wav)
    else:
        svc_convert(a16, b16, b_svc_wav, args, log)

    # ---- 3. 抽特征(用户音频 -> ot 槽; B_svc -> ts 槽) ----
    log.info("加载 samoye 特征提取器(whisper/hubert/crepe)...")
    extractor = SamoyeExtractor(_ROOT / "samoye", device=device, need=("ppg", "vec", "f0"))

    b16_svc = to_wav16(b_svc_wav, work / "ref.svc.16k.wav", log)
    wav16_a = common.decode16(a16)
    wav16_b = common.decode16(b16_svc)

    # ---- 4. 去头静音 + 长度对齐 ----
    trim_s = 0.0
    off16 = 0
    if args.trim_silence:
        trim_s = common.leading_silence_seconds(wav16_a, wav16_b, SR16, args.silence_thr)
        off16 = int(trim_s * SR16)
        log.info("开头静音 %.3fs, 两路一起裁掉", trim_s)
    wav16_a, wav16_b = wav16_a[off16:], wav16_b[off16:]
    # 两路同一时间基准: 静音裁剪 + --start-sec 的绝对偏移一起作用
    skip16 = off16 + int(max(0.0, args.start_sec) * SR16)
    if skip16 > 0:
        wav16_a, wav16_b = wav16_a[skip16 - off16:], wav16_b[skip16 - off16:]
        log.info("起点偏移: 静音 %.3fs + --start-sec %.1fs = %.3fs", off16 / SR16, args.start_sec, skip16 / SR16)

    n_a, n_b = len(wav16_a), len(wav16_b)
    if n_a != n_b:
        if args.align_mode == "truncate":
            n = min(n_a, n_b)
            log.info("两路时长不一致(%.3fs / %.3fs), truncate 到 %.3fs",
                     n_a / SR16, n_b / SR16, n / SR16)
            wav16_a, wav16_b = wav16_a[:n], wav16_b[:n]
        else:
            n = max(n_a, n_b)
            log.info("两路时长不一致(%.3fs / %.3fs), pad 到 %.3fs",
                     n_a / SR16, n_b / SR16, n / SR16)
            wav16_a = np.pad(wav16_a, (0, n - n_a))
            wav16_b = np.pad(wav16_b, (0, n - n_b))
    if args.max_seconds and args.max_seconds > 0:
        n = int(args.max_seconds * SR16)
        wav16_a, wav16_b = wav16_a[:n], wav16_b[:n]
        log.info("截取前 %.1fs", args.max_seconds)
    dur_s = len(wav16_a) / SR16
    skip_s = skip16 / SR16
    log.info("处理窗口: 起点 %.3fs, 长度 %.3fs (两路已对齐)", skip_s, dur_s)

    log.info("抽取特征: 用户音频 -> ot 槽 / SVC后参考音频 -> ts 槽")
    feats_a = extract_feats(extractor, wav16_a)
    feats_b = extract_feats(extractor, wav16_b)
    del extractor
    torch.cuda.empty_cache()

    T50 = min(len(feats_a["ppg"]), len(feats_b["ppg"]))
    T = T50 // 2
    if T < 2:
        raise SystemExit(f"有效帧太少(T={T}), 音频过短")
    feat_ot = build_feature(feats_a, T)   # 用户音频 -> 跑调/ot 位置
    feat_ts = build_feature(feats_b, T)   # 转换后参考音频 -> 时间偏移/ts 位置
    log.info("25Hz 网格: %d 帧 (%.2fs), feat_dim=%d", T, T / MODEL_RATE, feat_ts.shape[1])

    # ---- 5. RVQ 编码两路(与特征同窗) ----
    lat_a, cod_a = work / "user.lat.npy", work / "user.codes.npy"
    lat_b, cod_b = work / "ref.lat.npy", work / "ref.codes.npy"
    rvq_encode(args.acestep_python, a16, lat_a, cod_a, skip_s, dur_s, args.gpu,
               args.codebook, log, dry=args.dry_run)
    rvq_encode(args.acestep_python, b16_svc, lat_b, cod_b, skip_s, dur_s, args.gpu,
               args.codebook, log, dry=args.dry_run)
    if args.dry_run:
        log.info("[dry-run] 到此为止")
        return

    codes_a = np.load(cod_a).T      # (Q,T) -> (T,Q)
    codes_b = np.load(cod_b).T
    Tc = min(codes_a.shape[0], codes_b.shape[0], T)
    log.info("RVQ 码: 用户 %s / 参考 %s -> 对齐到 %d 帧", codes_a.shape, codes_b.shape, Tc)
    feat_ot, feat_ts = feat_ot[:Tc], feat_ts[:Tc]
    codes_ot, codes_ts = codes_a[:Tc], codes_b[:Tc]
    T = Tc

    # ---- 6. 加载对齐模型 + 滑窗自回归 ----
    model, latent_dim = load_align_model(args.ckpt, device, log)
    latent, f0_bins = sliding_generate(model, feat_ts, feat_ot, codes_ts, codes_ot,
                                       T, win, ov, latent_dim, args.readout, device, log)
    lat_path = work / "out.latent.npy"
    np.save(lat_path, latent)
    log.info("输出 latent: %s -> %s", latent.shape, lat_path)

    # ---- 7. f0 -> csv ----
    f0_hz_25 = bins_to_hz(f0_bins)
    voiced = float((f0_bins > 0).mean())
    f0_100 = np.repeat(f0_hz_25, 4)          # 25Hz -> 100Hz
    f0_path = Path(args.out_f0)
    f0_path.parent.mkdir(parents=True, exist_ok=True)
    common.write_f0_csv(f0_100, f0_path)
    nz = f0_hz_25[f0_hz_25 > 0]
    log.info("f0 已写出: %s (100Hz, %d 帧, voiced=%.3f%s)", f0_path, len(f0_100), voiced,
             f", 范围 {nz.min():.1f}-{nz.max():.1f}Hz" if nz.size else ", 全静音")

    # ---- 8. VAE 解码 -> 输出音频 ----
    out_audio = Path(args.out_audio)
    out_audio.parent.mkdir(parents=True, exist_ok=True)
    tmp_wav = work / "out.wav"
    vae_decode(args.acestep_python, lat_path, tmp_wav, args.gpu, args.notch, log)
    if out_audio.suffix.lower() == ".wav":
        shutil.copyfile(tmp_wav, out_audio)
    else:
        run(["ffmpeg", "-y", "-v", "error", "-i", str(tmp_wav),
             "-vn", "-c:a", "aac", "-b:a", "192k", str(out_audio)], log)
    log.info("输出音频: %s (%.2fs)", out_audio, T / MODEL_RATE)

    if not args.keep_work:
        shutil.rmtree(work, ignore_errors=True)
    else:
        log.info("中间产物保留在: %s", work)

    log.info("=" * 70)
    log.info("完成. 音频=%s  f0=%s", out_audio, f0_path)
    log.info("=" * 70)


if __name__ == "__main__":
    main()
