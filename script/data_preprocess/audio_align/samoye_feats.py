#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""samoye 侧特征(whisper ppg / hubert / f0)的常驻模型封装。

samoye 自带的 whisper_svc/inference.py、hubert/inference.py、pitch/inference.py
都是"命令行跑一个文件 -> 存一个 npy"的形式, 每次都要重新加载 2.9G 的 whisper。
这里把三个模型一次性加载后常驻显存, 直接吃内存里的波形、吐 numpy 数组。

**分块逻辑与噪声注入都逐行复刻了 samoye 的实现**, 保证特征分布与
svc_inference.py 训练/推理时看到的一致:
    whisper: 15s 一段, mel 上加 N(0, 0.1) 噪声, 每段取前 len//320 帧
    hubert : 20s 一段
    f0     : 复刻 pitch/inference.py::compute_f0_sing —— crepe hop=320(50Hz),
             fmin=50 fmax=1000 model=full, 再 repeat 2 得到 100Hz, 最后 5 点均值滤波

与 samoye 的唯一差异: f0 额外返回 periodicity(crepe 本来就一起算出来了, 白拿),
供后续判断清浊音; compute_f0_sing 里 return_periodicity=False 把它丢了。
f0 里的 NaN(filter.mean 会把 0 变成 NaN)统一填 0, 与"f0<=0 表示无音高"的约定一致。
"""

import os
import sys
from pathlib import Path

import numpy as np
import torch

from frame_rate import SR16

WHISPER_CHUNK = 15 * SR16   # samoye: 15s 一段
HUBERT_CHUNK = 20 * SR16    # samoye: 20s 一段
PPG_HOP = 320               # -> 50Hz
F0_HOP = 320                # crepe hop, repeat 2 后 -> 100Hz
VEC_DIM = 256
# 注意: whisper ppg 的维度取自模型(large-v2 是 **1280**)。samoye 的
# whisper_svc/inference.py 里注释写的 "dim=1024" 是错的, 别照抄。


def ensure_samoye_on_path(samoye_root):
    """把 samoye 根目录挂到 sys.path, 使 whisper_svc / hubert / crepe 可导入。"""
    root = str(Path(samoye_root).resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    return root


class SamoyeExtractor:
    """常驻显存的 whisper / hubert / crepe 特征提取器。

    need 里没写的模型不会被加载 —— 例如 audio_ori 只要 rvq, 就不必吃 whisper 的显存。
    """

    def __init__(self, samoye_root, device="cuda", need=("ppg", "vec", "f0")):
        self.root = Path(ensure_samoye_on_path(samoye_root))
        self.device = str(device)
        self.half = not self.device.startswith("cpu")
        self.need = set(need)

        self.whisper = None
        self.hubert = None
        self._crepe = None
        self.ppg_dim = None

        if "ppg" in self.need:
            from whisper_svc.inference import load_model as load_whisper
            ckpt = self.root / "whisper_pretrain" / "large-v2.pt"
            if not ckpt.is_file():
                raise FileNotFoundError(f"缺少 whisper 权重: {ckpt}")
            self.whisper = load_whisper(str(ckpt), self.device)
            self.ppg_dim = int(self.whisper.dims.n_audio_state)

        if "vec" in self.need:
            from hubert.inference import load_model as load_hubert
            ckpt = self.root / "hubert_pretrain" / "hubert-soft-0d54a1f4.pt"
            if not ckpt.is_file():
                raise FileNotFoundError(f"缺少 hubert 权重: {ckpt}")
            self.hubert = load_hubert(str(ckpt), self.device)

        if "f0" in self.need:
            import crepe
            self._crepe = crepe

    # ----------------------------------------------------------------- #
    # whisper ppg, 50Hz x 1024
    # ----------------------------------------------------------------- #
    @torch.no_grad()
    def _ppg_chunk(self, seg):
        from whisper_svc.audio import log_mel_spectrogram

        ppgln = seg.shape[0] // PPG_HOP
        if ppgln <= 0:
            return np.zeros((0, self.ppg_dim), dtype=np.float32)
        # samoye 传的是 CPU numpy, STFT 就落在 CPU 上 —— 7 进程并跑时这是最大的 CPU 瓶颈。
        # log_mel_spectrogram 是 device-aware 的(window 和 mel filters 都按 audio.device 建),
        # 先把波形搬上 GPU, 整个 mel 就在 GPU 上算, 数学等价。
        seg_t = torch.from_numpy(np.ascontiguousarray(seg)).to(self.device)
        mel = log_mel_spectrogram(seg_t)
        if self.half:
            mel = mel.half()
        mel = mel + torch.randn_like(mel) * 0.1   # samoye 原样保留
        ppg = self.whisper.encoder(mel.unsqueeze(0))
        ppg = ppg.view(-1, ppg.shape[-1]).data.cpu().float().numpy()
        return ppg[:ppgln]

    def ppg(self, wav16):
        """whisper encoder 特征, 返回 (T, 1280) float32, 50Hz(large-v2 的 n_audio_state)。"""
        if self.whisper is None:
            raise RuntimeError("未加载 whisper(need 里没有 'ppg')")
        n = wav16.shape[0]
        out, idx = [], 0
        while idx + WHISPER_CHUNK < n:
            out.append(self._ppg_chunk(wav16[idx:idx + WHISPER_CHUNK]))
            idx += WHISPER_CHUNK
        if idx < n:
            out.append(self._ppg_chunk(wav16[idx:n]))
        if not out:
            return np.zeros((0, self.ppg_dim), dtype=np.float32)
        return np.concatenate(out, axis=0)

    # ----------------------------------------------------------------- #
    # hubert soft units, 50Hz x 256
    # ----------------------------------------------------------------- #
    @torch.no_grad()
    def _vec_chunk(self, seg):
        if seg.shape[0] < PPG_HOP:
            return np.zeros((0, VEC_DIM), dtype=np.float32)
        feats = torch.from_numpy(np.ascontiguousarray(seg)).to(self.device)
        feats = feats[None, None, :]
        if self.half:
            feats = feats.half()
        vec = self.hubert.units(feats)
        return vec.view(-1, vec.shape[-1]).data.cpu().float().numpy()

    def vec(self, wav16):
        """hubert soft units, 返回 (T, 256) float32, 50Hz。"""
        if self.hubert is None:
            raise RuntimeError("未加载 hubert(need 里没有 'vec')")
        n = wav16.shape[0]
        out, idx = [], 0
        while idx + HUBERT_CHUNK < n:
            out.append(self._vec_chunk(wav16[idx:idx + HUBERT_CHUNK]))
            idx += HUBERT_CHUNK
        if idx < n:
            out.append(self._vec_chunk(wav16[idx:n]))
        if not out:
            return np.zeros((0, VEC_DIM), dtype=np.float32)
        return np.concatenate(out, axis=0)

    # ----------------------------------------------------------------- #
    # f0 + periodicity, 100Hz
    # ----------------------------------------------------------------- #
    @torch.no_grad()
    def f0(self, wav16, batch_size=512):
        """返回 (f0, periodicity), 都是 (T,) float32, 100Hz。f0 单位 Hz, 0 表示无音高。"""
        if self._crepe is None:
            raise RuntimeError("未加载 crepe(need 里没有 'f0')")
        crepe = self._crepe

        if wav16.shape[0] < F0_HOP:
            return (np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32))

        audio = torch.tensor(np.copy(wav16))[None]
        # 去掉 randn 噪声: 会翻转 crepe 八度歧义决策(188067/203150), 使 f0 非确定
        # (原: audio = audio + torch.randn_like(audio) * 0.001)
        pitch, periodicity = crepe.predict(
            audio, SR16, F0_HOP, 50, 1000, "full",
            batch_size=batch_size, device=self.device, return_periodicity=True,
        )
        # 50Hz -> 100Hz, 与 compute_f0_sing 一致(np.repeat 对 tensor 会走
        # torch 的 __array_function__ 分发, 返回的仍是 tensor)
        pitch = np.repeat(pitch, 2, -1)
        periodicity = np.repeat(periodicity, 2, -1)
        pitch = crepe.filter.mean(pitch, 5).squeeze(0)
        periodicity = crepe.filter.median(periodicity, 7).squeeze(0)

        pitch = _to_numpy(pitch)
        periodicity = _to_numpy(periodicity)
        # filter.mean 会把 0 变成 NaN, 这里统一填 0(= 无音高)
        pitch = np.nan_to_num(pitch, nan=0.0, posinf=0.0, neginf=0.0)
        periodicity = np.nan_to_num(periodicity, nan=0.0, posinf=0.0, neginf=0.0)
        return pitch.astype(np.float32), periodicity.astype(np.float32)


def _to_numpy(x):
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)
