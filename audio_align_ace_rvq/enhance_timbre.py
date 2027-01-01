#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""enhance_timbre.py — 音色增强训练(独立脚本, 不改 train.py / dataset.py / model.py)。

目标(用户需求): 把 RVQ decoder 接在模型输出后面, 用 samoye 的 spk encoder 对解码出的
音频算音色, 让输出**更接近"跑调音频"的音色、远离"节奏偏移音频"的音色**:

    L_spk = (1 - cos(e_out, e_ot))  +  neg_w * relu(cos(e_out, e_ts) - margin)
                     ↑ 拉近 data/audio_outtune            ↑ 推离 data/audio_timeshift

可微分链路(全程一个 torch 图, 梯度一直回传到 transformer):
    model._hidden(feat_ts, feat_ot, codes_ts, codes_ot, codes_ori, f0_bins)
      → 逐 RVQ 头 logits → softmax 期望读出 Σ_q p·cb_q  (= 推理端的 soft 读出, 训练/推理一致)
      → latent (B, T, 64)
      → ACE-Step VAE decoder(Oobleck, 冻结) → 波形 48kHz 立体声
      → 16k 单声道(torchaudio 重采样) → sound_norm + trim + preemph
      → STFT 1024/256 + 80 维 mel(逐位复刻 samoye AudioProcessor.melspectrogram)
      → LSTMSpeakerEncoder(冻结) → 256 维音色向量 e_out

环境: **acestep**(VAE 解码要 diffusers; 该 env 没有 librosa, 所以 mel 用 torch 复刻,
mel 基矩阵预先用 audio_edit env 的 librosa 算好存成 npy, 见 --mel-basis)。

与 train.py 的关系: 完全独立 —— 自己的 ckpt 目录、自己的日志、自己的优化器/调度器。
原 CE+f0 损失可作"锚"保留(--ce-weight, 默认 1.0, 防止对齐能力被音色目标带偏), 设 0
即为纯音色微调。本脚本单卡运行(GPU 由 CUDA_VISIBLE_DEVICES 指定), 不需要 torchrun。

用法:
    CUDA_VISIBLE_DEVICES=0 python enhance_timbre.py --config config_phase3.yaml \\
        --ckpt   __PFROOT__/models/audio_align_ace_rvq/ckpts_phase3/latest.pt \\
        --ckpt-dir __PFROOT__/models/audio_align_ace_rvq/ckpts_enhance \\
        --steps 1000 --batch-size 2 --lr 5e-5 --eval-every 100 --save-every 200

注意: --steps 是**本次要跑的步数**(不是 train.py 那种绝对 global_step)。每次启动都从
--ckpt 载入模型权重、优化器与调度器全新(微调语义); ckpt 记 base_step 便于追溯。
"""
from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.checkpoint import checkpoint as cp
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

HERE = Path(__file__).resolve().parent
# sys.path 顺序是承重的: audio_align_ace 目录里也有 dataset.py/model.py, 必须让本工程
# (HERE) 排在最前, 否则静默 import 到错模块 —— insert(0) 后插的在前, 所以 HERE 最后插。
for _extra in (HERE.parent / "audio_align_ace", HERE.parent / "samoye"):
    sys.path.insert(0, str(_extra))
sys.path.insert(0, str(HERE))

from dataset import (MODEL_RATE, NpzReader, _f0_window, _feat_window,  # noqa: E402
                     build_feature, f0_to_bins, load_ids)
from model import RvqAlignConfig, RvqAlignModel                     # noqa: E402
from vae_fsq import decode_audio_stereo, load_vae                   # noqa: E402
from speaker.models.lstm import LSTMSpeakerEncoder                   # noqa: E402

log = logging.getLogger("enhance_timbre")

# ---------------------------------------------------------------- #
# samoye spk encoder 侧的音频率(逐项对齐 AudioProcessor 的默认/配置值)
# ---------------------------------------------------------------- #
SPK_SR = 16000
SPK_MEL = 80
SPK_N_FFT = 1024
SPK_HOP = 256
SPK_WIN = 1024
SPK_PREEMPH = 0.98        # config.audio.preemphasis
SPK_TOP_DB = 60.0         # config.audio.trim_db
SPK_MARGIN = SPK_SR // 100          # trim_silence 的 0.01s 边距
SPK_REF_DB = 20.0         # ref_level_db
SPK_MIN_DB = -100.0       # min_level_db
SPK_MAX_NORM = 4.0        # max_norm(对称归一化)
SPK_SPEC_GAIN = 20.0      # spec_gain
SPK_NUM_FRAMES = 250      # compute_embedding 的窗长(mel 帧)
SPK_NUM_EVAL = 10         # compute_embedding 的窗数


# ---------------------------------------------------------------- #
# 音频段解码 + 音色 mel(复刻 samoye AudioProcessor.melspectrogram)
# ---------------------------------------------------------------- #
def seg_decode(path: Path, start_sec: float, dur_sec: float,
               sr: int = SPK_SR, mono: bool = True,
               channels: int = 1, ffmpeg: str = "ffmpeg") -> torch.Tensor:
    """ffmpeg 段解码(-ss 在 -i 前 = 快速 seek)-> torch float32 (channels, S)。

    参考音频(m4a)和 spk encoder 都是这么进来的: datasets 是 AAC, soundfile 读不了,
    统一走 ffmpeg 管道(与 vae_fsq.decode_audio_stereo 同一思路)。
    """
    cmd = [ffmpeg, "-v", "error", "-ss", f"{start_sec:.3f}", "-t", f"{dur_sec:.3f}",
           "-i", str(path), "-vn", "-ac", str(channels), "-ar", str(sr),
           "-f", "f32le", "-acodec", "pcm_f32le", "-"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg 解码失败({path}): "
                           f"{proc.stderr.decode(errors='replace')[-300:]}")
    x = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    if x.size == 0:
        raise RuntimeError(f"解码结果为空: {path} @ {start_sec}s")
    if channels == 1:
        return torch.from_numpy(x)
    return torch.from_numpy(x).reshape(-1, channels).T


def duration_sec(path: Path) -> float:
    """ffprobe 读时长; 失败返回 0(调用方当作不可用)。"""
    try:
        p = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                            "-of", "default=nw=1:nk=1", str(path)],
                           capture_output=True, timeout=30)
        return float(p.stdout.decode().strip())
    except Exception:
        return 0.0


def durations_sec(paths) -> list:
    """批量读时长。必须并发: 串行 ffprobe 1.6 万首要 ~7 分钟, 64 线程只要 ~20s
    (实测 3000 首 3.6s), 否则脚本光启动就卡死。"""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(min(64, max(1, len(paths)))) as ex:
        return list(ex.map(duration_sec, paths))


def spk_trim(y: torch.Tensor) -> torch.Tensor:
    """复刻 AudioProcessor.trim_silence: 先各去 0.01s 边距, 再按 RMS 的 -60dB 门限裁。"""
    if y.numel() > 2 * SPK_MARGIN:
        y = y[SPK_MARGIN:-SPK_MARGIN]
    if y.numel() < SPK_N_FFT:
        return y
    half = SPK_N_FFT // 2
    yp = F.pad(y, (half, half))                                # librosa: center=True, 0 填充
    frames = yp.unfold(0, SPK_N_FFT, SPK_HOP)                  # (nf, 1024)
    rms = frames.pow(2).mean(dim=-1).clamp_min(1e-10).sqrt()
    db = 20.0 * torch.log10(rms)
    keep = (db - db.max()) > -SPK_TOP_DB
    idx = keep.nonzero().flatten()
    if idx.numel() == 0:                                       # 全静音: 不裁(对齐 helper 的容错)
        return y
    start = int(idx[0]) * SPK_HOP
    end = min(y.numel(), (int(idx[-1]) + 1) * SPK_HOP)
    return y[start:end]


def spk_sound_norm(x: torch.Tensor) -> torch.Tensor:
    """复刻 AudioProcessor.sound_norm: x / |x|max * 0.95。"""
    peak = x.abs().max()
    if not torch.isfinite(peak) or float(peak.detach()) <= 0:
        return x
    return x / peak * 0.95


def spk_mel(wav16: torch.Tensor, mel_basis: torch.Tensor) -> torch.Tensor:
    """16k 单声道波形 -> 音色 mel (T', 80)。逐位复刻 SpkEncoderHelper 的实际调用链:

        load_wav: trim_silence(top_db=60, 边距0.01s) -> sound_norm(x/|x|max*0.95)
        melspectrogram: preemphasis(0.98) -> STFT(1024/256, hann, center, reflect)
                        -> |·| -> mel 基矩阵 -> 20*log10(max(·,1e-5))
                        -> normalize(ref=20, min=-100, ±4 对称裁剪)

    顺序很关键: helper 是 **先 trim 后 norm**(load_wav 里), 反过来在整曲上会得到不同的
    裁剪位置。校验脚本 make_spk_mel_basis.py 用同一顺序与参考实现对拍。
    """
    if wav16.numel() == 0:
        return torch.zeros(0, SPK_MEL, dtype=torch.float32)
    y = spk_trim(wav16)
    y = spk_sound_norm(y)
    if y.numel() < SPK_N_FFT:
        y = F.pad(y, (0, SPK_N_FFT - y.numel()))
    y = torch.cat([y[:1], y[1:] - SPK_PREEMPH * y[:-1]])       # lfilter([1,-a],[1],x)

    win = torch.hann_window(SPK_WIN, device=y.device, dtype=y.dtype, periodic=True)
    D = torch.stft(y, SPK_N_FFT, SPK_HOP, SPK_WIN, win,
                   center=True, pad_mode="reflect", return_complex=True)   # (513, T')
    S = torch.matmul(mel_basis, D.abs())                       # (80, T')
    S = SPK_SPEC_GAIN * torch.log10(S.clamp_min(1e-5))
    S = S - SPK_REF_DB
    S = (S - SPK_MIN_DB) / (-SPK_MIN_DB)
    S = (2.0 * SPK_MAX_NORM) * S - SPK_MAX_NORM
    S = S.clamp(-SPK_MAX_NORM, SPK_MAX_NORM)
    return S.transpose(0, 1).contiguous()                      # (T', 80)


def spk_embed(mel: torch.Tensor, spk_enc: LSTMSpeakerEncoder,
              num_frames: int = SPK_NUM_FRAMES, num_eval: int = SPK_NUM_EVAL,
              grad: bool = False) -> torch.Tensor:
    """mel (T', 80) -> 256 维音色向量。复刻 LSTMSpeakerEncoder.compute_embedding(infer=True):
    在 T' 上均布 num_eval 个 num_frames 帧的窗 -> LSTM 逐窗 -> 取末帧 + L2 归一化 -> 求均值。
    grad=True 时不用 .inference()(那个带 @torch.no_grad), 手动走 layers + normalize。

    注意: cuDNN 的 RNN 反向只在 training 模式可用, 所以 grad=True 时要切到 train()。
    这个网络里没有 dropout/BatchNorm(只有 LSTM + Linear + L2 归一化), train/eval 前向
    结果完全相同, 因此切换不改变数值, 只是让反向能跑。

    注意: 输出是"num_eval 个已归一化窗向量的均值", 范数 ~0.63 而非 1 —— 比较时
    必须用真余弦(见 cos()), 不能直接点积。
    """
    T = mel.shape[0]
    if T == 0:
        return torch.zeros(spk_enc.proj_dim, device=mel.device or "cpu")
    nf = min(int(num_frames), T)
    offs = np.linspace(0, T - nf, num=num_eval).astype(int)
    frames = torch.stack([mel[int(o):int(o) + nf] for o in offs], dim=0)   # (K, nf, 80)
    if grad:
        was_training = spk_enc.training
        spk_enc.train()
        try:
            d = spk_enc.layers(frames)                         # (K, nf, proj)
        finally:
            spk_enc.train(was_training)
        d = F.normalize(d[:, -1], p=2, dim=1) if spk_enc.use_lstm_with_projection \
            else F.normalize(d, p=2, dim=1)
    else:
        with torch.no_grad():
            d = spk_enc.layers(frames)
            d = F.normalize(d[:, -1], p=2, dim=1) if spk_enc.use_lstm_with_projection \
                else F.normalize(d, p=2, dim=1)
    return d.mean(dim=0)


def cos(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """真余弦。

    注意不要在已"看着归一化"的向量上偷懒用点积: spk_embed 的输出是 10 个 L2 归一化
    窗向量的均值, 范数约 0.63 而非 1 —— 点积会低估相似度(实测把一个 1.0 的真实匹配
    算成 0.40)。所以这里显式除以模长。
    """
    return F.cosine_similarity(a.flatten(), b.flatten(), dim=0, eps=1e-8)


# ---------------------------------------------------------------- #
# 音频文件定位: 目录里的音频**不保证是 m4a**
# (audio_ori_old 实测 = 14224 个 m4a + 2751 个 mp3, 早期版本硬编码 .m4a 会把
#  这 2751 首的 ori 静默当成"缺失")。按扩展名优先级逐个试, 全无则返回首选路径
# (让调用方走 is_file() 判缺的既有逻辑)。
# ---------------------------------------------------------------- #
AUDIO_EXTS = (".m4a", ".mp3", ".wav", ".flac", ".ogg", ".aac")


def audio_path(d: Path, sid) -> Path:
    """在目录 d 里找 (sid + 任一已知音频扩展名), 返回首个存在者。"""
    for ext in AUDIO_EXTS:
        p = Path(d) / f"{sid}{ext}"
        if p.is_file():
            return p
    return Path(d) / f"{sid}{AUDIO_EXTS[0]}"


# ---------------------------------------------------------------- #
# 数据集: 标准窗 + 同一秒起点的"跑调/节奏偏移"音色目标
# ---------------------------------------------------------------- #
class EnhanceDataset(Dataset):
    """一个 25Hz 窗(C=750 帧=30s)的标准输入 + 对应秒数上的 ot/ts 音色 mel。

    窗口取样逻辑与 RvqAlignDataset 完全一致(同样的随机起点、同样的短歌兜底),
    额外把 start25 和两个音色目标 mel 一起返回。
    """

    def __init__(self, ids, cache_dir: Path, chunk_frames: int, mel_basis: torch.Tensor,
                 pos_dir: Path, neg_dir: Path, ori_dir=None,
                 ot_route: str = "outtune_noise", ts_route: str = "timeshift",
                 timbre_span_sec: float = 10.0,
                 is_train: bool = True, seed: int = 0, ffmpeg: str = "ffmpeg"):
        self.ids = list(ids)
        self.cache_dir = Path(cache_dir)
        self.chunk_frames = chunk_frames
        self.mel_basis = mel_basis                  # (80, 513) CPU
        self.pos_dir = Path(pos_dir)
        self.neg_dir = Path(neg_dir)
        self.ori_dir = Path(ori_dir) if ori_dir is not None else None
        self.ot_route = ot_route
        self.ts_route = ts_route          # ts 槽的 cache 子目录名(phase4 = timeshift_svc)
        # 音色目标只取窗口"最后 span 秒"的音频段 —— 必须与训练时解码的那段 latent
        # (timbre_from_latent_span 取窗口尾部 timbre_span_frames 帧)覆盖同一段音频,
        # 否则拿 30s 目标的 embedding 去比 10s 输出的 embedding, 不是同一个量。
        self.timbre_span_sec = float(timbre_span_sec)
        self.is_train = is_train
        self.seed = seed
        self.ffmpeg = ffmpeg

    def __len__(self):
        return len(self.ids)

    def _target_mel(self, path: Path, start_sec: float, dur_sec: float):
        """段级音色 mel; 段太短/解码失败返回 None(由 __getitem__ 处理)。"""
        if not path.is_file():
            return None
        try:
            wav = seg_decode(path, start_sec, dur_sec, channels=1, ffmpeg=self.ffmpeg)
        except RuntimeError:
            return None
        if wav.numel() < SPK_SR // 2:          # <0.5s: 没内容可测
            return None
        return spk_mel(wav, self.mel_basis)

    def __getitem__(self, idx):
        sid = self.ids[idx]
        C = self.chunk_frames

        with NpzReader(self.cache_dir / self.ts_route / f"{sid}.npz") as zts, \
                NpzReader(self.cache_dir / self.ot_route / f"{sid}.npz") as zot, \
                NpzReader(self.cache_dir / "ori" / f"{sid}.npz") as zori:
            for z, nm in ((zts, self.ts_route), (zot, self.ot_route), (zori, "ori")):
                if not z.has("rvq_codes"):
                    raise RuntimeError(f"缓存缺少 rvq_codes({sid}/{nm}), 需先跑 encode_rvq_codes")

            codes_ts = np.asarray(zts.read("rvq_codes")).T.astype(np.int64)
            codes_ot = np.asarray(zot.read("rvq_codes")).T.astype(np.int64)
            codes_ori = np.asarray(zori.read("rvq_codes")).T.astype(np.int64)
            T = min(codes_ts.shape[0], codes_ot.shape[0], codes_ori.shape[0])

            if T >= C:
                if self.is_train:
                    start = int(torch.randint(0, T - C + 1, (1,)).item())
                else:
                    start = (self.seed + idx) % (T - C + 1)
                feat_ts = _feat_window(zts, start, C)
                feat_ot = _feat_window(zot, start, C)
                f0_bins = _f0_window(zori, start, C)
                codes_ts = codes_ts[start:start + C]
                codes_ot = codes_ot[start:start + C]
                codes_ori = codes_ori[start:start + C]
                mask = np.zeros(C, dtype=bool)
            else:
                feat_ts = build_feature(zts.asdict(), T)
                feat_ot = build_feature(zot.asdict(), T)
                f0_bins = f0_to_bins(zori.read("f0"), zori.read("pd"), T)
                codes_ts = codes_ts[:T]
                codes_ot = codes_ot[:T]
                codes_ori = codes_ori[:T]
                mask = np.zeros(C, dtype=bool)
                mask[T:] = True
                start = 0

        def _pad(a):
            out = np.zeros((C,) + a.shape[1:], dtype=a.dtype)
            out[: a.shape[0]] = a
            return out

        # 音色目标: 与窗口"尾部那段解码 latent"覆盖同一段音频。
        # 窗口是 [start, start+C) 帧(25Hz), 解码只取尾部 timbre_span_frames 帧, 对应
        # 音频 [start_sec + (C - span_frames)/25, start_sec + C/25) —— 目标是 30s 段的话
        # 两边长度不一致, 比出来的余弦不是同一段内容。所以这里按 span 对齐取。
        start_sec = (start + C) / MODEL_RATE - self.timbre_span_sec
        span = self.timbre_span_sec
        mel_pos = self._target_mel(audio_path(self.pos_dir, sid), start_sec, span)
        mel_neg = self._target_mel(audio_path(self.neg_dir, sid), start_sec, span)
        # ori 段只用于 baseline 诊断(量化"真值离谁更近"), 不参与 loss
        mel_ori = (self._target_mel(audio_path(self.ori_dir, sid), start_sec, span)
                   if self.ori_dir is not None else None)

        return {
            "feat_ts": torch.from_numpy(_pad(feat_ts)),
            "feat_ot": torch.from_numpy(_pad(feat_ot)),
            "codes_ts": torch.from_numpy(_pad(codes_ts)),
            "codes_ot": torch.from_numpy(_pad(codes_ot)),
            "codes_ori": torch.from_numpy(_pad(codes_ori)),
            "f0_bins_ori": torch.from_numpy(_pad(f0_bins)),
            "mask": torch.from_numpy(mask),
            "mel_pos": mel_pos,
            "mel_neg": mel_neg,
            "mel_ori": mel_ori,
            "sid": sid,
        }


def collate_enhance(batch):
    out = {}
    for k in batch[0]:
        if k in ("mel_pos", "mel_neg", "mel_ori", "sid"):
            out[k] = [b[k] for b in batch]          # 变长/可为 None/字符串: 保持列表
        else:
            out[k] = torch.stack([b[k] for b in batch], dim=0)
    return out


def baseline_diagnostic(pack, spk_enc, positive_is_outtune: bool = True) -> dict:
    """量化本 loss 相对**真值**的方向: 目标音色(ori, 即模型要复刻的)到底离谁更近。

    这是这个目标能不能学的判据。取窗口同一段上的 ori/ot/ts 三条音色向量:
      gap = cos(e_ori, e_pos) - cos(e_ori, e_neg)
    若 gap 在样本间均值为负、且 gap>0 占比远低于 50%, 说明真值本身就更靠近 neg,
    那么 L=(1-cos(e_out,e_pos))+λ·relu(cos(e_out,e_neg)-m) 的梯度方向在样本间自相
    抵消 —— 这条 loss 不构成一个可学的"音色轴", 训练会朝没意义的方向漂。
    """
    e_pos = [spk_embed(m.to(next(spk_enc.parameters()).device), spk_enc, grad=False)
             for m in pack["mel_pos"] if m is not None]
    e_neg = [spk_embed(m.to(next(spk_enc.parameters()).device), spk_enc, grad=False)
             for m in pack["mel_neg"] if m is not None]
    e_ori = [spk_embed(m.to(next(spk_enc.parameters()).device), spk_enc, grad=False)
             for m in pack["mel_ori"] if m is not None]
    n = min(len(e_pos), len(e_neg), len(e_ori))
    if n == 0:
        return {}
    gaps = [float(cos(e_ori[i], e_pos[i]) - cos(e_ori[i], e_neg[i])) for i in range(n)]
    cp = [float(cos(e_ori[i], e_pos[i])) for i in range(n)]
    cn = [float(cos(e_ori[i], e_neg[i])) for i in range(n)]
    cpn = [float(cos(e_pos[i], e_neg[i])) for i in range(n)]
    g = np.asarray(gaps)
    return {"n": n, "gap_mean": float(g.mean()), "gap_med": float(np.median(g)),
            "gap_pos_frac": float((g > 0).mean()), "cos_ori_pos": float(np.mean(cp)),
            "cos_ori_neg": float(np.mean(cn)), "cos_pos_neg": float(np.mean(cpn))}


# ---------------------------------------------------------------- #
# 损失: 逐 RVQ 头 CE/acc/l2 + 音色对比项
# ---------------------------------------------------------------- #
def heads_forward(raw_model, h, codes_ori, mask, layer_w=None, l2_w=0.0):
    """逐 RVQ 头算 CE/acc, 并回传 soft 读出期望 latent(音色项要用)。

    公式与 train.py::rvq_heads_loss 一致(逐头 checkpoint 省显存), 额外返回
    lat_exp (B,T,64) = Σ_q softmax(logits_q) @ cb_q —— 这正是推理端 soft/proj 读出
    用的期望 latent, 所以音色损失训练的读出与推理一致。
    """
    cb = raw_model.codebook
    Q = raw_model.cfg.num_quantizers
    train_mode = h.requires_grad
    ce, accs = 0.0, []
    lat_exp = None

    def head_terms(head, tgt_q, cb_q, w):
        logits_q = head(h)                                        # (B,T,V)
        V = logits_q.shape[-1]
        tgt = tgt_q.masked_fill(mask, -100)
        ce_q = F.cross_entropy(logits_q.reshape(-1, V), tgt.reshape(-1).long(),
                               reduction="none").reshape(tgt.shape)
        ce_q = ce_q.masked_fill(mask, 0.0).sum() / max(int((~mask).sum()), 1)
        pred = logits_q.argmax(dim=-1)
        ok = (pred == tgt_q) & (~mask)
        acc_q = ok.sum().float() / max(int((~mask).sum()), 1)
        lat_q = torch.softmax(logits_q.float(), dim=-1) @ cb_q     # (B,T,D)
        return ce_q, lat_q, acc_q

    for q in range(Q):
        w = 1.0 if layer_w is None else layer_w[q]
        cb_q = cb[q].to(h.dtype)
        if train_mode:
            ce_q, lat_q, acc_q = cp(head_terms, raw_model.rvq_heads[q],
                                    codes_ori[..., q], cb_q, w, use_reentrant=False)
        else:
            ce_q, lat_q, acc_q = head_terms(raw_model.rvq_heads[q], codes_ori[..., q], cb_q, w)
        ce = ce + w * ce_q
        lat_exp = lat_q if lat_exp is None else lat_exp + lat_q
        accs.append(acc_q.detach())

    if l2_w > 0.0:
        lat_true = sum(cb[q][codes_ori[..., q].long()] for q in range(Q))
        diff = lat_exp - lat_true.to(lat_exp.dtype)
        l2 = (diff.double() ** 2).sum(dim=-1) / cb.shape[-1]
        l2 = l2.masked_fill(mask, 0.0).sum() / max(int((~mask).sum()), 1)
    else:
        l2 = torch.tensor(0.0, device=h.device)
    accs_t = torch.stack(accs)
    return ce / Q, accs_t.mean().item(), accs_t.tolist(), l2, lat_exp


def vae_decode_latent(vae, lat: torch.Tensor) -> torch.Tensor:
    """latent (T,64) -> 波形 (2, S) @48kHz。vae.decode 在 eval 下是确定性的。

    走 _decode(等价 decode 的 else 分支), 避开 use_slicing 分支。decode 只做
    self.decoder(z), 所以下面的逐 block checkpoint 覆盖的是整条解码链。
    """
    z = lat.transpose(0, 1).unsqueeze(0)                       # (1, 64, T)
    return vae._decode(z).sample[0]


def enable_decoder_block_checkpoint(vae) -> int:
    """把 OobleckDecoder 的每个 block 包成 checkpoint(细粒度重算)。

    实测(24G 卡, fp32, 见 probe_enh_mem.py): 250 帧(10s)解码 前向+反向
      整段不包     11.92G
      逐 block 重算 7.27G     <- 省 4.7G
    必须原地替换 decoder.block[i].forward, 因为 _decode 只调 self.decoder(z),
    没有可插入的装饰层。返回被包的 block 数。
    """
    n = 0
    for blk in vae.decoder.block:
        if getattr(blk, "_enh_ckpt", False):
            continue
        orig = blk.forward

        def make(o):
            def fwd(x, *a, **kw):
                if torch.is_grad_enabled() and x.requires_grad:
                    return cp(o, x, use_reentrant=False)
                return o(x)
            return fwd
        blk.forward = make(orig)
        blk._enh_ckpt = True
        n += 1
    return n


def timbre_from_latent_span(vae, spk_enc, lat_span: torch.Tensor, mel_basis: torch.Tensor,
                            grad: bool) -> torch.Tensor:
    """把一段 latent (T_span,64) 解码成音频并算音色向量。

    为什么只取一段(而不是整窗 750 帧=30s): 30s 波形的解码激活放不进 24G
    (最后一级 block 是 128ch x 1.44M 采样, 单张量 fp32 就 737MB, 前向即 OOM)。
    音色本身是长时统计量 —— spk encoder 自己的 compute_embedding 也只取 10 个
    4s 窗再平均, 所以取窗口尾部的一段(默认 10s)足够代表音色, 梯度照样回传到
    那一整段的 latent 与该段之外的上下文(transformer 是双向/因果注意力)。
    """
    wav = vae_decode_latent(vae, lat_span)                              # (2, S)
    wav16 = torchaudio_resample(wav, 48000, SPK_SR)                     # (2, S')
    mono = wav16.mean(dim=0)                                            # 单声道(同 librosa)
    mel = spk_mel(mono, mel_basis)
    return spk_embed(mel, spk_enc, grad=grad)


def torchaudio_resample(wav: torch.Tensor, sr_in: int, sr_out: int) -> torch.Tensor:
    """torchaudio 重采样(可微)。没有 torchaudio 时退化为线性插值。"""
    try:
        import torchaudio.functional as AF
        return AF.resample(wav, sr_in, sr_out)
    except Exception:                                                   # noqa: BLE001
        n = int(round(wav.shape[-1] * sr_out / sr_in))
        return F.interpolate(wav.unsqueeze(0), size=n, mode="linear",
                             align_corners=False).squeeze(0)


# ---------------------------------------------------------------- #
# 载入 samoye spk encoder(冻结)
# ---------------------------------------------------------------- #
def load_spk_encoder(ckpt_path: Path, device: str) -> LSTMSpeakerEncoder:
    enc = LSTMSpeakerEncoder(input_dim=SPK_MEL, proj_dim=256, lstm_dim=768,
                             num_lstm_layers=3, use_lstm_with_projection=True)
    state = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    enc.load_state_dict(state["model"])
    enc.eval().to(device)
    for p in enc.parameters():
        p.requires_grad_(False)
    log.info("spk encoder 已载入(冻结): %s", ckpt_path)
    return enc


def main():
    p = argparse.ArgumentParser(description="音色增强训练(独立于 train.py)")
    p.add_argument("--config", default="config_phase3.yaml")
    p.add_argument("--ckpt", required=True, help="起始权重(如 ckpts_phase3/latest.pt)")
    p.add_argument("--ckpt-dir", required=True, help="增强训练的 ckpt 输出目录(独立)")
    p.add_argument("--steps", type=int, default=1000, help="本次训练步数(非绝对值)")
    p.add_argument("--batch-size", type=int, default=1,
                   help="默认 1: 音色项要逐首解码 10s 波形, B=2 在 24G 卡上余量太小(实测)")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--min-lr", type=float, default=1e-6)
    p.add_argument("--warmup-steps", type=int, default=50)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--save-every", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--val-samples", type=int, default=4)
    p.add_argument("--numbered-every", type=int, default=0,
                   help="每 N 步额外落一个 enh{N}.pt(约1.9GB/个)。0=只维护 latest.pt+best.pt"
                        "(长跑默认: 3天~45万步, 若每500步一个编号 ckpt = ~1.7TB 撑爆磁盘)")
    p.add_argument("--resume", action="store_true",
                   help="从 --ckpt 还原 optimizer/scheduler/step 接着跑(中断续训); "
                        "--steps 此时是绝对目标步数, LR 按其余弦位置继续")
    # ---- 音色损失权重 ----
    p.add_argument("--loss-mode", choices=("rank", "abs"), default="rank",
                   help="rank(默认)= hinge(c_neg - c_pos + margin), 要求到 pos 比到 neg 更近; "
                        "abs = (1-c_pos) + neg_w*relu(c_neg - neg_margin) 的绝对式")
    p.add_argument("--rank-margin", type=float, default=0.10,
                   help="rank 模式的间隔(本任务余弦多在 0.93~0.97, 故取 0.1 量级)")
    p.add_argument("--spk-weight", type=float, default=1.0,
                   help="音色对比项总权重")
    p.add_argument("--neg-weight", type=float, default=0.5,
                   help="abs 模式负项(推离 neg 音色)权重")
    p.add_argument("--neg-margin", type=float, default=0.3,
                   help="abs 模式负项 hinge margin")
    # ---- 原目标锚(防对齐能力退化) ----
    p.add_argument("--ce-weight", type=float, default=1.0, help="原 RVQ/f0 CE 锚权重, 0=纯音色")
    p.add_argument("--f0-weight", type=float, default=1.0)
    p.add_argument("--l2-weight", type=float, default=0.5, help="soft 读出 L2 项权重")
    # ---- 数据/音色目标 ----
    p.add_argument("--pos-dir", default="data/audio_outtune",
                   help="正样本音色来源(跑调音频)目录")
    p.add_argument("--neg-dir", default="data/audio_timeshift",
                   help="负样本音色来源(节奏偏移/换音色音频)目录")
    p.add_argument("--ori-dir", default="data/audio_ori",
                   help="原音频目录(仅用于 baseline 诊断: 量化真值离谁更近), 空串=关")
    p.add_argument("--ts-route", default=None,
                   help="ts 槽的 cache 子目录名(默认: config 的 data.ts_route, 再退回 timeshift)")
    p.add_argument("--loss-csv", default=None,
                   help="loss 曲线 CSV 路径(默认: ckpt_dir/loss_curve_enhance.csv)")
    p.add_argument("--baseline-samples", type=int, default=64,
                   help="启动时先跑多少样本的 baseline 诊断(>0 才跑)。注意 n<32 时 gap 的"
                        "符号不可信: 实测 n=8 给出 +0.10, n=300 给出 -0.03(同一批数据)")
    p.add_argument("--mel-basis", default=None,
                   help="spk mel 基矩阵 npy(默认: 脚本同目录 spk_mel_basis.npy)")
    p.add_argument("--spk-ckpt", default=None,
                   help="samoye spk encoder 权重(默认 speaker_pretrain/best_model.pth.tar)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--dist", action="store_true",
                   help="torchrun 多卡模式(DDP)。单卡直接跑不要给这个参数。"
                        "DDP 下日志/CSV/ckpt 只由 rank0 写, 其余 rank 静默")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ffmpeg", default="ffmpeg")
    p.add_argument("--timbre-span-frames", type=int, default=250,
                   help="音色项解码的 latent 帧数(25Hz; 250=10s)。30s(750)解码带梯度在 "
                        "24G 卡上前向即 OOM, 取窗口尾部这一段(见 timbre_from_latent_span)")
    args = p.parse_args()

    # ---- 分布式(DDP)初始化 ----
    # torchrun 会注入 RANK / LOCAL_RANK / WORLD_SIZE; 只有给了 --dist 才走 DDP 路径,
    # 否则保持原来的单卡语义(直接 python enhance_timbre.py 也能跑)。
    if args.dist:
        if "LOCAL_RANK" not in os.environ:
            p.error("--dist 需要由 torchrun 启动(缺 LOCAL_RANK 环境变量)")
        dist.init_process_group(backend="nccl")
        args.gpu = int(os.environ["LOCAL_RANK"])
        rank = dist.get_rank()
        world = dist.get_world_size()
    else:
        rank, world = 0, 1
    is_main = rank == 0

    logging.basicConfig(level=logging.INFO if is_main else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    if not is_main:
        log.setLevel(logging.WARNING)

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.cuda.set_device(args.gpu)
    device = f"cuda:{args.gpu}"

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    root = Path(cfg["root"])
    cache_dir = Path(cfg["cache_dir"])
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    pos_dir = Path(args.pos_dir) if Path(args.pos_dir).is_absolute() else root / args.pos_dir
    neg_dir = Path(args.neg_dir) if Path(args.neg_dir).is_absolute() else root / args.neg_dir
    mel_basis_path = Path(args.mel_basis) if args.mel_basis else HERE / "spk_mel_basis.npy"
    spk_ckpt = Path(args.spk_ckpt) if args.spk_ckpt else \
        HERE.parent / "samoye" / "speaker_pretrain" / "best_model.pth.tar"

    for path, what in ((Path(args.ckpt), "起始 ckpt"), (mel_basis_path, "mel 基矩阵"),
                       (spk_ckpt, "spk encoder 权重")):
        if not path.is_file():
            p.error(f"{what}不存在: {path}")
    for d, what in ((pos_dir, "正样本音频目录"), (neg_dir, "负样本音频目录")):
        if not d.is_dir():
            p.error(f"{what}不存在: {d}")
    ori_dir = None
    if args.ori_dir:
        _od = Path(args.ori_dir) if Path(args.ori_dir).is_absolute() else root / args.ori_dir
        if _od.is_dir():
            ori_dir = _od
        else:
            log.warning("ori 目录不存在(%s), baseline 诊断关闭", _od)

    basis_np = np.load(mel_basis_path).astype(np.float32)
    assert basis_np.shape == (SPK_MEL, SPK_N_FFT // 2 + 1), f"mel 基矩阵形状异常 {basis_np.shape}"
    basis = torch.from_numpy(basis_np)

    # ---- 模型(可训练) ----
    mc = cfg["model"]
    model_cfg = RvqAlignConfig(
        d_model=mc["d_model"], n_head=mc["n_head"], n_enc_layers=mc["n_enc_layers"],
        n_dec_layers=mc["n_dec_layers"], d_ff=mc["d_ff"], dropout=mc["dropout"],
        ppg_dim=mc["ppg_dim"], vec_dim=mc["vec_dim"], mel_dim=mc["mel_dim"],
        latent_dim=mc["latent_dim"], num_quantizers=mc["num_quantizers"],
        codebook_size=mc["codebook_size"], f0_bins=mc["f0_bins"],
        rope_base=mc["rope_base"], max_seq_len=mc["max_seq_len"],
        rvq_codebook_path=mc["rvq_codebook_path"],
    )
    model = RvqAlignModel(model_cfg).to(device)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    base_step = int(ck.get("step", 0))
    if is_main:
        log.info("起始权重 %s (step %d)", args.ckpt, base_step)
    model.train()

    # DDP 包裹(在所有 rank 载入同一份权重之后)。梯度在 backward 时 all-reduce,
    # 因此有效 batch = batch_size * world —— 跨卡是"一个大 batch", 不是 8 个独立 run。
    if world > 1:
        model = DDP(model, device_ids=[args.gpu], broadcast_buffers=False)
    # 前向/取头都用未包裹的 net: DDP 的梯度同步挂在参数自身的 backward hook 上,
    # 所以只要 loss.backward() 经过同一批参数就会 all-reduce, 不依赖 DDP.forward。
    net = model.module if isinstance(model, DDP) else model

    # ---- 冻结的 VAE 解码器 + spk encoder ----
    vae = load_vae(device=device, dtype="float32")
    for q in vae.parameters():
        q.requires_grad_(False)
    n_blk = enable_decoder_block_checkpoint(vae)
    log.info("VAE decoder 逐 block 梯度检查点已启用(%d 个 block)", n_blk)
    spk_enc = load_spk_encoder(spk_ckpt, device)
    basis_dev = basis.to(device)

    tr = cfg["train"]
    dc = cfg["data"]
    # ts 槽的 cache 子目录: 命令行优先, 否则跟 config(phase4 = timeshift_svc), 再退回 timeshift
    ot_route = dc.get("ot_route", "outtune")
    ts_route = args.ts_route or dc.get("ts_route", "timeshift")
    chunk_frames = int(round(dc["chunk_s"] * dc["model_rate"]))
    hw = tr.get("rvq_head_weights")
    layer_w = None
    if hw:
        s = sum(float(x) for x in hw)
        layer_w = [float(x) * len(hw) / s for x in hw]

    train_ids, val_ids = load_ids(cfg["id_list"], dc["val_fraction"], args.seed)
    n_all = len(train_ids) + len(val_ids)
    # 只保留两个音色目标音频都在、且整曲足够长的 id。
    # 长度门槛是必需的: 窗口长度 = chunk_s, 若曲子短于 2 个窗口, 抽样窗口会贴到曲尾,
    # 段解码拿不到足够样本 -> 音色目标变成零填充的垃圾数据(实测会静默毁掉这一项)。
    min_sec = 3.0 * dc["chunk_s"]

    def _keep(ids):
        paths = [audio_path(pos_dir, i) for i in ids]
        durs = durations_sec(paths)
        out = []
        for i, p, d in zip(ids, paths, durs):
            if not (p.is_file() and audio_path(neg_dir, i).is_file()):
                continue
            if d < min_sec:
                continue
            out.append(i)
        return out

    train_ids, val_ids = _keep(train_ids), _keep(val_ids)
    log.info("可用 id(音色目标齐全且曲长 >= %.0fs): train %d, val %d (原始共 %d)",
             min_sec, len(train_ids), len(val_ids), n_all)
    if not train_ids:
        p.error("没有同时具备 pos/neg 音色目标的 id")

    ds_kw = dict(cache_dir=cache_dir, chunk_frames=chunk_frames, mel_basis=basis,
                 pos_dir=pos_dir, neg_dir=neg_dir, ori_dir=ori_dir, ot_route=ot_route,
                 ts_route=ts_route,
                 timbre_span_sec=args.timbre_span_frames / MODEL_RATE,
                 ffmpeg=args.ffmpeg, seed=args.seed)
    train_ds = EnhanceDataset(train_ids, is_train=True, **ds_kw)
    val_ds = EnhanceDataset(val_ids[:max(args.val_samples, 1)], is_train=False, **ds_kw)
    # DDP 下用 DistributedSampler 切片(每个 rank 只看 1/world), shuffle 由 sampler 负责;
    # 单卡时保持原来的 shuffle=True。evaluate 只在 rank0 做, 用不上 sampler。
    train_sampler = DistributedSampler(train_ds, num_replicas=world, rank=rank,
                                       shuffle=True, drop_last=True) if world > 1 else None
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=train_sampler is None,
                              sampler=train_sampler,
                              num_workers=args.workers, collate_fn=collate_enhance,
                              drop_last=True, persistent_workers=args.workers > 0,
                              prefetch_factor=2 if args.workers > 0 else None)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0,
                            collate_fn=collate_enhance)
    if is_main:
        log.info("world=%d batch/卡=%d 有效 batch=%d", world, args.batch_size,
                 args.batch_size * world)
        log.info("ot_route=%s ts_route=%s chunk_frames=%d batch=%d lr=%g steps=%d spk_w=%g loss=%s(%s)",
                 ot_route, ts_route, chunk_frames, args.batch_size, args.lr, args.steps,
                 args.spk_weight, args.loss_mode,
                 f"m={args.rank_margin}" if args.loss_mode == "rank"
                 else f"neg_w={args.neg_weight} m={args.neg_margin}")

    # ---- 启动前的 baseline 诊断: 目标本身是否成立 ----
    # 断点续训时模型已训过, baseline 只描述"数据方向", 跑一次(n=64)意思一下即可。
    if args.baseline_samples > 0 and ori_dir is not None and not args.resume:
        probe_ids = train_ids[:args.baseline_samples]
        if probe_ids:
            probe_ds = EnhanceDataset(probe_ids, cache_dir=cache_dir,
                                      chunk_frames=chunk_frames, mel_basis=basis,
                                      pos_dir=pos_dir, neg_dir=neg_dir, ori_dir=ori_dir,
                                      ot_route=ot_route, ts_route=ts_route,
                                      timbre_span_sec=args.timbre_span_frames / MODEL_RATE,
                                      is_train=False,
                                      ffmpeg=args.ffmpeg, seed=args.seed)
            probe_pack = collate_enhance([probe_ds[i] for i in range(len(probe_ds))])
            bd = baseline_diagnostic(probe_pack, spk_enc)
            if bd:
                log.info("[baseline] n=%d cos(ori,pos)=%.4f cos(ori,neg)=%.4f cos(pos,neg)=%.4f",
                         bd["n"], bd["cos_ori_pos"], bd["cos_ori_neg"], bd["cos_pos_neg"])
                log.info("[baseline] gap=cos(ori,pos)-cos(ori,neg): 均值 %+.4f 中位 %+.4f "
                         "| gap>0 占比 %.0f%%", bd["gap_mean"], bd["gap_med"],
                         100 * bd["gap_pos_frac"])
                if bd["n"] < 32:
                    log.warning("[baseline] n=%d 太小, gap 符号不可信(实测 n=8 给 +0.10、"
                                "n=300 给 -0.03), 请用 --baseline-samples 300 复核",
                                bd["n"])
                if bd["gap_mean"] < 0 or bd["gap_pos_frac"] < 0.4:
                    log.warning("[baseline] 警告: 真值(ori)反而更靠近 neg(节奏偏移)音色 —— "
                                "本 loss 的梯度方向与数据给的方向相反, 训练会朝无意义方向漂。"
                                " 详见 README 的实测数据。")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay, betas=(0.9, 0.95))

    def lr_lambda(step):
        if step < args.warmup_steps:
            return step / max(1, args.warmup_steps)
        prog = min(1.0, (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps))
        ratio = args.min_lr / args.lr
        return ratio + (1 - ratio) * 0.5 * (1 + np.cos(np.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    # ---- 断点续训: 从 --ckpt 还原优化器/调度器/步数 ----
    start_step = 0
    best_gap = float("-inf")
    if args.resume:
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        if "optimizer" in ck and ck.get("optimizer"):
            opt.load_state_dict(ck["optimizer"])
        if "scheduler" in ck and ck.get("scheduler"):
            sched.load_state_dict(ck["scheduler"])
        start_step = int(ck.get("step", 0))
        if is_main:
            log.info("续训: 从 %s 还原 optimizer/scheduler, 起点 enh step %d, "
                     "本次目标步数 %d", args.ckpt, start_step, args.steps)
    # best 阈值也恢复: 重启后只有超过**历史最优**才刷新 best.pt, 不被更差的覆盖。
    if args.resume and is_main:
        _bp = ckpt_dir / "best.pt"
        if _bp.is_file():
            try:
                _b = torch.load(_bp, map_location="cpu", weights_only=False)
                if _b.get("val_gap") is not None:
                    best_gap = float(_b["val_gap"])
                    log.info("恢复 best 阈值: 历史最优 gap=%.4f (step %s)",
                             best_gap, _b.get("step"))
            except Exception as e:                                # noqa: BLE001
                log.warning("best.pt 读取失败(忽略, 从头计 best): %s", e)

    def _state(step, extra=None):
        # ckpt 必须存**未包裹**的 state_dict(去掉 module. 前缀), 这样单卡/其它脚本
        # 都能直接 load_state_dict。
        raw = model.module if isinstance(model, DDP) else model
        state = {"model": raw.state_dict(), "optimizer": opt.state_dict(),
                 "scheduler": sched.state_dict(), "step": step, "base_step": base_step,
                 "world_size": world, "enhance_args": vars(args)}
        if extra:
            state.update(extra)
        return state

    def _write(state, path: Path):
        tmp = ckpt_dir / (path.name + ".tmp")
        torch.save(state, tmp)
        tmp.replace(path)

    def save_latest(step):
        """滚动 latest.pt(原子替换)。只由 rank0 写(1.9GB/次, 8 个 rank 同写会互相盖)。"""
        if not is_main:
            return
        _write(_state(step), ckpt_dir / "latest.pt")
        log.info("已保存 latest.pt (enh step %d)", step)

    def save_numbered(step):
        """编号 ckpt。长跑默认关(--numbered-every 0), 防止几天内撑爆磁盘。"""
        if not is_main:
            return
        path = ckpt_dir / f"enh{step}.pt"
        _write(_state(step), path)
        log.info("已保存编号 ckpt: %s (enh step %d)", path, step)

    def save_best(step, gap):
        """验证 gap 新高时的 best.pt(同样含 optimizer/scheduler, 可直接用来续训)。
        gap 存进 state, 重启后能恢复"全历史最优"而不被更差的 gap 覆盖。"""
        if not is_main:
            return
        _write(_state(step, {"val_gap": gap}), ckpt_dir / "best.pt")
        log.info("验证 gap 新高 %.4f -> best.pt (enh step %d)", gap, step)

    # ---- loss 曲线 CSV(独立于主训练, 默认落在 ckpt_dir 里) ----
    csv_path = Path(args.loss_csv) if args.loss_csv else ckpt_dir / "loss_curve_enhance.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    def loss_csv_row(step, phase, spk, cos_pos, cos_neg, ce, f0, acc, lr):
        """append 一行到 loss CSV; 首次写表头。写失败只警告, 不打断训练。仅 rank0。"""
        if not is_main:
            return
        try:
            new = not csv_path.exists()
            with open(csv_path, "a", encoding="utf-8") as f:
                if new:
                    f.write("step,phase,spk_loss,cos_pos,cos_neg,gap,ce,f0,acc,lr\n")
                gap = (cos_pos - cos_neg) if (cos_pos == cos_pos and cos_neg == cos_neg) else float("nan")
                f.write(f"{step},{phase},{spk:.6f},{cos_pos:.6f},{cos_neg:.6f},"
                        f"{gap:.6f},{ce:.6f},{f0:.6f},{acc:.6f},{lr:.8e}\n")
        except OSError as e:                                      # noqa: BLE001
            log.warning("loss CSV 写入失败(%s): %s", csv_path, e)

    def timbre_metrics(pack, with_grad: bool):
        """返回 (loss_spk 均值, cos_pos 均值, cos_neg 均值, 参与样本数)。

        段音色目标缺失(mel_pos/mel_neg 为 None, 曲子太短等)的样本跳过音色项,
        只让它们走 CE/f0 锚 —— 不能拿零填充当音色目标。
        """
        tot, cp_sum, cn_sum, n = 0.0, 0.0, 0.0, 0
        B = pack["feat_ts"].shape[0]
        for i in range(B):
            if pack["mel_pos"][i] is None or pack["mel_neg"][i] is None:
                continue
            lat = pack["latent_exp"][i]                        # (T, 64)
            span = lat[-args.timbre_span_frames:]              # 尾巴那段(可微)
            e_out = timbre_from_latent_span(vae, spk_enc, span, basis_dev, grad=with_grad)
            e_pos = spk_embed(pack["mel_pos"][i].to(device), spk_enc, grad=False)
            e_neg = spk_embed(pack["mel_neg"][i].to(device), spk_enc, grad=False)
            c_pos, c_neg = cos(e_out, e_pos), cos(e_out, e_neg)
            if args.loss_mode == "rank":
                # 排序 hinge: 要求"到 pos 的余弦比到 neg 的余弦高出至少 margin"。
                # 这是对"更接近 pos / 远离 neg"的直接编码, 且自适应余弦量级 ——
                # 关键: 本任务里余弦都在 0.93~0.97 区间, 绝对阈值式 hinge(如 0.3)
                # 会永久饱和, 负项恒以满强度推, 输出被推离自然音色(实测见 README)。
                spk_loss = torch.relu(c_neg - c_pos + args.rank_margin)
            else:
                spk_loss = (1.0 - c_pos) + args.neg_weight * torch.relu(
                    c_neg - args.neg_margin)
            tot = tot + spk_loss
            cp_sum += float(c_pos.detach())
            cn_sum += float(c_neg.detach())
            n += 1
        if n == 0:
            zero = torch.zeros((), device=device, requires_grad=with_grad)
            return zero, float("nan"), float("nan"), 0
        return tot / n, cp_sum / n, cn_sum / n, n

    @torch.no_grad()
    def evaluate(step):
        model.eval()
        rows = []
        for pack in val_loader:
            feat_ts = pack["feat_ts"].to(device)
            h = net._hidden(feat_ts, pack["feat_ot"].to(device),
                            pack["codes_ts"].to(device),
                            pack["codes_ot"].to(device),
                            pack["codes_ori"].to(device), pack["f0_bins_ori"].to(device))
            _, _, _, _, lat_exp = heads_forward(net, h, pack["codes_ori"].to(device),
                                                pack["mask"].to(device), layer_w, 0.0)
            pack["latent_exp"] = lat_exp
            _, c_pos, c_neg, _n = timbre_metrics(pack, with_grad=False)
            if _n:
                rows.append((pack["sid"][0], c_pos, c_neg))
        if rows:
            mp = float(np.mean([r[1] for r in rows]))
            mn = float(np.mean([r[2] for r in rows]))
            log.info("eval step %d: cos(out,pos)=%.4f cos(out,neg)=%.4f gap=%+.4f",
                     step, mp, mn, mp - mn)
            loss_csv_row(step, "val", float("nan"), mp, mn, float("nan"),
                         float("nan"), float("nan"), opt.param_groups[0]["lr"])
        model.train()
        gap = (mp - mn) if rows else float("nan")
        return rows, gap

    # ================= 训练循环 =================
    t0 = time.time()
    step = start_step
    run_spk = run_ce = 0.0
    run_n = 0                     # 累计参与求和的样本数(DDP 下各 rank 的 batch 可能不同)
    model.train()
    epoch = 0
    while step < args.steps:
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)     # 每个 epoch 重新洗牌(否则各 rank 每轮同序)
        epoch += 1
        for pack in train_loader:
            step += 1
            feat_ts = pack["feat_ts"].to(device, non_blocking=True)
            codes_ori = pack["codes_ori"].to(device, non_blocking=True)
            f0_bins = pack["f0_bins_ori"].to(device, non_blocking=True)
            mask = pack["mask"].to(device, non_blocking=True)

            h = net._hidden(feat_ts, pack["feat_ot"].to(device, non_blocking=True),
                            pack["codes_ts"].to(device, non_blocking=True),
                            pack["codes_ot"].to(device, non_blocking=True),
                            codes_ori, f0_bins,
                            enc_padding_mask=mask, dec_padding_mask=mask)
            ce, acc, accs, l2, lat_exp = heads_forward(net, h, codes_ori, mask,
                                                       layer_w, args.l2_weight)
            f0_logits = net.f0_head(h)
            ce_f0 = F.cross_entropy(f0_logits.reshape(-1, f0_logits.shape[-1]),
                                    f0_bins.masked_fill(mask, -100).reshape(-1).long())
            pack["latent_exp"] = lat_exp
            spk_loss, c_pos, c_neg, _n = timbre_metrics(pack, with_grad=True)

            loss = (args.spk_weight * spk_loss
                    + args.ce_weight * (ce + args.f0_weight * ce_f0)
                    + args.l2_weight * l2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            sched.step()
            run_b = pack["feat_ts"].shape[0]          # 本 rank 本 step 的实际样本数
            run_spk += float(spk_loss.detach()) * _n
            run_ce += float(ce.detach()) * run_b
            run_n += run_b

            if step % args.log_every == 0 and is_main:
                ms = (time.time() - t0) / step * 1000
                mem = torch.cuda.max_memory_allocated(args.gpu) / 1e9
                accs_str = " ".join(f"{a:.3f}" for a in accs)
                den = max(run_n, 1)
                spk_avg, ce_avg, f0_v = run_spk / den, run_ce / den, float(ce_f0.detach())
                lr_now = opt.param_groups[0]["lr"]
                log.info("enh step %d/%d spk=%.4f(cos_pos=%.3f cos_neg=%.3f) ce=%.4f "
                         "f0=%.4f acc=%.3f lr=%.2e mem=%.1fG %.0fms/step acc_l=[%s]",
                         step, args.steps, spk_avg, c_pos, c_neg,
                         ce_avg, f0_v, acc, lr_now, mem, ms, accs_str)
                loss_csv_row(step, "train", spk_avg, c_pos, c_neg, ce_avg, f0_v, acc, lr_now)
                run_spk = run_ce = 0.0
                run_n = 0

            if step % args.save_every == 0:
                save_latest(step)
                if args.numbered_every > 0 and step % args.numbered_every == 0:
                    save_numbered(step)
            if step % args.eval_every == 0 and is_main:
                _rows, gap = evaluate(step)
                if gap == gap and gap > best_gap:      # NaN 不参与
                    best_gap = gap
                    save_best(step, gap)
                torch.cuda.empty_cache()
            if step >= args.steps:
                break

    save_latest(step)
    if is_main:
        bg = f"  best_gap={best_gap:+.4f}" if best_gap > float("-inf") else ""
        log.info("增强训练结束: %d 步, 用时 %.1f 分钟%s", step, (time.time() - t0) / 60, bg)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
