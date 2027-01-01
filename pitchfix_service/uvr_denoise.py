#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""UVR 预处理 (p40 pitchfix 版): 用户的音频 -> pyloudnorm -14 LUFS
-> 1_HP-UVR 声伴分离取人声 -> UVR-DeEcho-DeReverb 去混响。返回处理后的 wav 路径。

与 4090 align_service/uvr_denoise.py 同一套 (模型目录改为 /data/code/PythonProjects/pitchfix/uvr_models)。
denoise=false 时原样返回输入路径。
"""
import os
import time
from pathlib import Path

import numpy as np

UVR_MODEL_DIR = os.environ.get(
    "PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix") + "/uvr_models"
TARGET_LUFS = -14.0
_PEAK_CEIL = 0.99


def _load_audio(p):
    import soundfile as sf
    try:
        x, sr = sf.read(str(p), dtype="float32", always_2d=True)
        return x, sr
    except Exception:
        # m4a/mp3 等 soundfile 不支持的格式 -> ffmpeg 转 wav 再读
        import subprocess, tempfile, os as _os
        src = str(p)
        tmp = tempfile.mktemp(suffix=".wav")
        subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                        "-y", "-i", src, "-ac", "1", "-ar", "48000", tmp], check=True)
        x, sr = sf.read(tmp, dtype="float32", always_2d=True)
        _os.unlink(tmp)
        return x, sr


def _save_audio(p, x, sr, subtype="PCM_16"):
    import soundfile as sf
    sf.write(str(p), x, sr, subtype=subtype)


def normalize_lufs(x, sr, target=TARGET_LUFS):
    """pyloudnorm 整体响度归一到 target LUFS, 峰值超限时按比例压回。"""
    import numpy as np
    import pyloudnorm as pyln
    mono = x.mean(1).astype(np.float64)
    meter = pyln.Meter(sr)
    try:
        loud = meter.integrated_loudness(mono)
    except Exception:
        loud = -70.0
    if not np.isfinite(loud):
        loud = -70.0
    gain = target - loud
    y = x * (10 ** (gain / 20))
    peak = np.abs(y).max()
    if peak > _PEAK_CEIL:
        y *= _PEAK_CEIL / peak
    return y.astype(np.float32), gain


def _separate(in_path, model_name, stem, out_dir, gpu_str):
    from audio_separator.separator import Separator
    sep = Separator(model_file_dir=UVR_MODEL_DIR, output_dir=out_dir,
                    output_format="WAV", output_single_stem=stem,
                    vr_params={"batch_size": 8, "window_size": 512, "aggression": 5,
                               "enable_tta": False, "enable_post_process": False,
                               "post_process_threshold": 0.2, "high_end_process": False})
    sep.load_model(model_name)
    outs = sep.separate(str(in_path))
    if isinstance(outs, list):
        outs = outs[0]
    return os.path.join(out_dir, outs) if not os.path.isabs(outs) else outs


def denoise_user_audio(user_path, workdir, gpu_str="0", log=None):
    """三步: loudnorm -> HP 人声(声伴分离) -> 去混响。返回 (最终路径, 信息 dict)。

    采样率策略: UVR 内部以 44.1k 处理, 输出转回输入的原始采样率, 后续管线不受影响。
    """
    t0 = time.time()
    user_path = str(user_path)
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    info = {"stages": []}

    x, sr = _load_audio(user_path)

    # 1) pyloudnorm -14 LUFS
    y, gain = normalize_lufs(x, sr)
    norm_path = workdir / "_denoise_norm.wav"
    _save_audio(norm_path, y, sr)
    info["stages"].append({"stage": "loudnorm", "gain_db": round(gain, 2)})
    if log:
        log(f"denoise/loudnorm gain {gain:+.2f} dB")

    # 2) 1_HP-UVR 声伴分离取人声
    t1 = time.time()
    voc_path = _separate(norm_path, "1_HP-UVR.pth", "Vocals", str(workdir), gpu_str)
    info["stages"].append({"stage": "hp_vocals", "elapsed_s": round(time.time() - t1, 1),
                           "file": Path(voc_path).name})
    if log:
        log(f"denoise/hp_vocals {time.time()-t1:.1f}s")

    # 3) DeEcho-DeReverb 去混响
    t2 = time.time()
    fin_path = _separate(voc_path, "UVR-DeEcho-DeReverb.pth", "No Reverb", str(workdir), gpu_str)
    info["stages"].append({"stage": "deecho", "elapsed_s": round(time.time() - t2, 1),
                           "file": Path(fin_path).name})
    if log:
        log(f"denoise/deecho {time.time()-t2:.1f}s")

    # 4) 回到输入采样率(与原声道数), 供管线直接用
    xf, srf = _load_audio(fin_path)
    if srf != sr:
        import librosa
        xf_t = []
        for c in range(xf.shape[1]):
            xf_t.append(librosa.resample(xf[:, c], orig_sr=srf, target_sr=sr))
        xf = np.stack(xf_t, axis=1).astype(np.float32)
        srf = sr
    if xf.shape[1] != x.shape[1]:
        if x.shape[1] == 1 and xf.shape[1] > 1:
            xf = xf.mean(1, keepdims=True)
        elif x.shape[1] > 1 and xf.shape[1] == 1:
            xf = np.repeat(xf, x.shape[1], axis=1)
    out_path = workdir / "_denoise_final.wav"
    _save_audio(out_path, xf, srf)
    # 清理中间文件, 只留最终
    for p in (norm_path, Path(voc_path), Path(fin_path)):
        try:
            Path(p).unlink()
        except Exception:
            pass
    info["elapsed_s"] = round(time.time() - t0, 1)
    info["final"] = str(out_path)
    if log:
        log(f"denoise/done {info['elapsed_s']}s -> {out_path.name}")
    return str(out_path), info
