import sys
import os
import subprocess
import tempfile
import numpy as np
import librosa
from difflib import SequenceMatcher
import pyloudnorm as pyln
import soundfile
from typing import List

CURRENT_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(CURRENT_PATH)
SAMOYE_PATH = os.path.join(CURRENT_PATH, "samoye")

def get_pitch(wave_path, pit_path):
    assert os.path.exists(wave_path)
    subprocess.run([sys.executable, os.path.join(SAMOYE_PATH, "pitch", "inference.py"), "-w", wave_path, "-p", pit_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def get_ppg(wave_path, ppg_path):
    assert os.path.exists(wave_path)
    subprocess.run([sys.executable, os.path.join(SAMOYE_PATH, "whisper_svc", "inference.py"), "-w", wave_path, "-p", ppg_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def get_vec(wave_path, vec_path):
    assert os.path.exists(wave_path)
    subprocess.run([sys.executable, os.path.join(SAMOYE_PATH, "hubert", "inference.py"), "-w", wave_path, "-v", vec_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def do_samoye(wave_path, ref_path, out_path, ppg_path=None, vec_path=None, pit_path=None, shift=0):
    try:
        # 如果没有提供 ppg/vec/pit，则生成临时文件
        ppg_temp = None
        vec_temp = None
        pit_temp = None
        if ppg_path is None:
            ppg_temp = tempfile.NamedTemporaryFile(suffix=".npy", delete=True) # 不创建实际文件
            ppg_path = ppg_temp.name
            get_ppg(wave_path, ppg_path)
        if vec_path is None:
            vec_temp = tempfile.NamedTemporaryFile(suffix=".npy", delete=True)
            vec_path = vec_temp.name
            get_vec(wave_path, vec_path)
        if pit_path is None:
            pit_temp = tempfile.NamedTemporaryFile(suffix=".npy", delete=True)
            pit_path = pit_temp.name
            get_pitch(wave_path, pit_path)
        
        # 测试whisper dtw
        # with tempfile.NamedTemporaryFile(suffix=".npy", delete=True) as ref_ppg_temp:
        #     ref_ppg_path = ref_ppg_temp.name
        #     get_ppg(ref_path, ref_ppg_path)
        #     # get_dtw(ppg_path, ref_ppg_path)

        # np.load(ppg_path, allow_pickle=True)

        subprocess.run([sys.executable, os.path.join(SAMOYE_PATH, "svc_inference.py"),
                        "--config", os.path.join(SAMOYE_PATH, "configs", "sovits_spk_1700h.yaml"),
                        "--model", os.path.join(SAMOYE_PATH, "sovits_spk_1700h_0020.pt"),
                        "--spk", ref_path,
                        "--wave", wave_path,
                        "--out_file", out_path,
                        "--ppg", ppg_path,
                        "--vec", vec_path,
                        "--pit", pit_path,
                        "--shift", str(int(shift))],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception as e:
        print(f"Error during Samoye processing: {e}")
    finally:
        if ppg_temp is not None:
            ppg_temp.close()
        if vec_temp is not None:
            vec_temp.close()
        if pit_temp is not None:
            pit_temp.close()

def loudness_match_ola(
    audio_a: np.ndarray,
    audio_b: np.ndarray,
    sr: int,
    seg_len: int = 65536,
    max_gain_db: float = 30.0,
) -> np.ndarray:
    """
    OLA 分段 RMS 响度匹配（数值稳定版本）

    audio_a: 被修改音频 (mono, float32/64)
    audio_b: 参考音频 (mono, float32/64)
    sr: 采样率（此版本未使用，仅保持接口一致）
    seg_len: 分段长度
    max_gain_db: 最大允许增益（防爆）
    """

    assert audio_a.ndim == 1
    assert audio_b.ndim == 1

    hop = seg_len // 4
    length = min(len(audio_a), len(audio_b))

    audio_a = audio_a[:length].astype(np.float64)
    audio_b = audio_b[:length].astype(np.float64)

    window = np.hanning(seg_len)

    out = np.zeros(length, dtype=np.float64)
    weight = np.zeros(length, dtype=np.float64)

    max_gain = 10 ** (max_gain_db / 20)

    for start in range(0, length - seg_len + 1, hop):
        end = start + seg_len

        seg_a = audio_a[start:end]
        seg_b = audio_b[start:end]

        # --- RMS 计算（带 epsilon 防止除零） ---
        rms_a = np.sqrt(np.mean(seg_a**2) + 1e-12)
        rms_b = np.sqrt(np.mean(seg_b**2) + 1e-12)

        if rms_a < 1e-10:
            continue

        gain = rms_b / rms_a

        # 限制最大增益
        gain = np.clip(gain, 1.0 / max_gain, max_gain)

        seg_matched = seg_a * gain
        seg_windowed = seg_matched * window

        out[start:end] += seg_windowed
        weight[start:end] += window

    # OLA 归一化
    nonzero = weight > 1e-8
    out[nonzero] /= weight[nonzero]

    # 全局清洗（防止任何异常值流出）
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    return out.astype(audio_a.dtype)

def loudness_match_ola_lufs(
    audio_a: np.ndarray,
    audio_b: np.ndarray,
    sr: int,
    seg_len: int = 65536
) -> np.ndarray:
    """
    audio_a: 被修改音频 (float32/float64, mono)
    audio_b: 参考音频 (float32/float64, mono)
    """
    assert audio_a.ndim == 1
    assert audio_b.ndim == 1

    hop = seg_len // 4
    length = min(len(audio_a), len(audio_b))

    audio_a = audio_a[:length].astype(np.float64)
    audio_b = audio_b[:length].astype(np.float64)

    window = np.hanning(seg_len)

    out = np.zeros(length, dtype=np.float64)
    weight = np.zeros(length, dtype=np.float64)

    meter = pyln.Meter(sr)
    max_gain_db = float(max_gain_db)

    for start in range(0, length - seg_len + 1, hop):
        end = start + seg_len

        seg_a = audio_a[start:end]
        seg_b = audio_b[start:end]

        try:
            lufs_ref = meter.integrated_loudness(seg_b)
            lufs_a = meter.integrated_loudness(seg_a)
        except Exception:
            continue

        # 严格有限性检查
        if not np.isfinite(lufs_ref) or not np.isfinite(lufs_a):
            continue

        gain_db = lufs_ref - lufs_a
        gain_db = np.clip(gain_db, -max_gain_db, max_gain_db)

        gain = 10 ** (gain_db / 20)

        seg_matched = seg_a * gain
        seg_windowed = seg_matched * window

        out[start:end] += seg_windowed
        weight[start:end] += window

    nonzero = weight > 1e-8
    out[nonzero] /= weight[nonzero]

    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    return out.astype(audio_a.dtype)


def audio_sync_normalize(wave_path, ref_path, out_path):
    audio_a, sr_a = librosa.load(wave_path, sr=None)
    audio_b, sr_b = librosa.load(ref_path, sr=sr_a)
    assert sr_a == sr_b
    audio_a_matched = loudness_match_ola(audio_a, audio_b, sr_a)
    soundfile.write(out_path, audio_a_matched, sr_a)

def best_shift(a: List[float], b: List[float]) -> float:
    assert len(a) == len(b)
    d = [ai - bi for ai, bi in zip(a, b)]
    d.sort()
    n = len(d)
    return d[n // 2]
