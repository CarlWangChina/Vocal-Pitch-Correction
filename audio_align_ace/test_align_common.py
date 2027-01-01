#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""audio_align_ace 两套模型(768 / melf0)推理测试的共享工具。

职责: 路径挂载、ffmpeg 解码、逐帧 log-mel(numpy 复刻 librosa)、开头静音检测、
crepe f0 -> csv、以及调用 audio_make_timeshift/audio_make_outtune 的 process_one
生成"节奏偏移"与"跑调"两个失真音频(与训练数据处理流程完全一致)。
"节奏+音准同时偏移"(both) 音频 = 对 outtune 结果再跑一次 timeshift(gen_timeshift)。

环境: 本模块本身 env-agnostic(只依赖 numpy/soundfile/ffmpeg/rubberband)。
mel 用 numpy 复刻 librosa Slaney 滤波器组, 实测与 audio_edit env 的 librosa 版
逐帧 mean |diff| ~0.015dB, 可直接替代(见 /tmp/verify_mel.py)。
"""
from __future__ import annotations

import os
import random
import sys
from pathlib import Path

import numpy as np

DEFAULT_ROOT = Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))
PREPROC_DIR = DEFAULT_ROOT / "script" / "data_preprocess" / "audio_align"
PREPROC_MAKE_DIR = DEFAULT_ROOT / "script" / "data_preprocess"
ACE_DIR = DEFAULT_ROOT / "audio_align_ace"

SR16 = 16000
SR48 = 48000
FFMPEG = "ffmpeg"
RUBBERBAND = "/usr/bin/rubberband"

# 与 audio_make_*.py argparse 默认值一致(即训练数据处理用的参数)
TIMESHIFT_CFG = {"min_seg_s": 0.25, "max_shift": 0.30, "max_global_shift": 0.5}
OUTTUNE_CFG = {"stable_ms": 200.0, "max_semitone": 0.5, "max_shift": 2.0,
               "min_seg_s": 0.05, "formant": True, "crisp": 5}


def add_paths():
    for p in (ACE_DIR, PREPROC_DIR, PREPROC_MAKE_DIR):
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)


def decode16(src, ffmpeg=FFMPEG):
    """ffmpeg 解码为 16kHz 单声道 float32(与 preprocess_align.decode_audio 一致)。"""
    from preprocess_align import decode_audio
    return decode_audio(str(src), SR16, ffmpeg)


def decode48_stereo(src, ffmpeg=FFMPEG):
    """ffmpeg 解码为 48kHz 立体声 float32 [2,S](参考对比用, 与模型输出同规格)。"""
    from vae_fsq import decode_audio_stereo
    return decode_audio_stereo(str(src), SR48, ffmpeg)


def log_mel_np(wav, sr=SR16, n_fft=1024, hop=160, n_mels=100, fmin=0.0, fmax=8000.0):
    """numpy 版 librosa melspectrogram + power_to_db, 返回 (T, n_mels) @100Hz。"""
    y = np.asarray(wav, dtype=np.float64)
    y = np.pad(y, (n_fft // 2, n_fft // 2), mode="reflect")
    n_frames = 1 + (len(y) - n_fft) // hop
    window = np.hanning(n_fft)
    nb = 1 + n_fft // 2
    power = np.empty((nb, n_frames), dtype=np.float64)
    for i in range(n_frames):
        seg = y[i * hop:i * hop + n_fft] * window
        spec = np.fft.rfft(seg, n=n_fft)
        power[:, i] = spec.real ** 2 + spec.imag ** 2

    def hz_to_mel(f):
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = np.log(6.4) / 27.0
        f = np.asarray(f, dtype=np.float64)
        m = f / f_sp
        if f.ndim == 0:
            return min_log_mel + np.log(float(f) / min_log_hz) / logstep if float(f) >= min_log_hz else float(m)
        m = m.copy()
        hi = f >= min_log_hz
        m[hi] = min_log_mel + np.log(f[hi] / min_log_hz) / logstep
        return m

    def mel_to_hz(m):
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = np.log(6.4) / 27.0
        m = np.asarray(m, dtype=np.float64)
        f = m * f_sp
        if m.ndim == 0:
            return min_log_hz * np.exp(logstep * (float(m) - min_log_mel)) if float(m) >= min_log_mel else float(f)
        f = f.copy()
        hi = m >= min_log_mel
        f[hi] = min_log_hz * np.exp(logstep * (m[hi] - min_log_mel))
        return f

    fftfreqs = np.linspace(0.0, sr / 2.0, nb)
    mel_f = mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2))
    fdiff = np.diff(mel_f)
    ramps = np.subtract.outer(mel_f, fftfreqs)
    weights = np.zeros((n_mels, nb), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))
    enorm = 2.0 / (mel_f[2:n_mels + 2] - mel_f[:n_mels])
    weights *= enorm[:, None]
    S = weights @ power
    S = 10.0 * np.log10(np.maximum(S, 1e-10))
    S = np.maximum(S, S.max() - 80.0)
    return S.T.astype(np.float32)


def leading_silence_seconds(wav_ts, wav_ot, sr, thr):
    """按 ts/ot 两路 RMS 取"有声音"的起始秒(模型输入的空头静音裁剪, 同 infer.py)。"""
    n = min(len(wav_ts), len(wav_ot))
    if n < sr:
        return 0.0
    n_sec = n // sr
    ts = wav_ts[: n_sec * sr].reshape(n_sec, sr)
    ot = wav_ot[: n_sec * sr].reshape(n_sec, sr)
    rms = np.maximum(np.sqrt(np.mean(ts ** 2, axis=1)),
                     np.sqrt(np.mean(ot ** 2, axis=1)))
    has_sound = rms >= thr
    if not has_sound.any():
        return 0.0
    return float(int(np.argmax(has_sound)))


def write_f0_csv(f0, path):
    """把 100Hz f0(Hz, 0=无音高)写成 samoye save_csv_pitch 格式(<m>m <s>s <ms>,<int>)。"""
    with open(path, "w", encoding="utf-8") as fh:
        for i in range(len(f0)):
            t = i * 10
            minute = t // 60000
            seconds = (t - minute * 60000) // 1000
            millisecond = t % 1000
            fh.write(f"{minute}m {seconds}s {millisecond:3d},{int(f0[i])}\n")


def gen_timeshift(src, out_path, seed=0):
    """rubberband --timemap 生成节奏偏移(保音高)音频, 同训练数据 pipeline。"""
    import audio_make_timeshift as m
    rng = random.Random(seed)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    err = m.process_one(str(src), str(out_path), rng, dict(TIMESHIFT_CFG), FFMPEG, RUBBERBAND)
    if err:
        raise RuntimeError(f"timeshift 生成失败: {err}")


def gen_outtune(src, f0_csv, out_path, seed=0):
    """rubberband --pitchmap 生成跑调(保节奏)音频, 同训练数据 pipeline。"""
    import audio_make_outtune as m
    rng = random.Random(seed)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    err = m.process_one(str(src), str(f0_csv), str(out_path), rng, dict(OUTTUNE_CFG), FFMPEG, RUBBERBAND)
    if err:
        raise RuntimeError(f"outtune 生成失败: {err}")


def save_wav(path, data, sr):
    import soundfile as sf
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, np.ndarray):
        arr = data
        if arr.ndim == 1:
            arr = arr[:, None]
        sf.write(str(path), arr, sr)
    else:  # torch [2, S]
        sf.write(str(path), data.T.numpy(), sr)
