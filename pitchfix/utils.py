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
import scipy.signal as signal
from scipy.signal import lfilter, butter, bilinear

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
                        "--model", os.path.join(SAMOYE_PATH, "vits_pretrain", "sovits_spk_1700h_0020.pt"),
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
    seg_len: int = 65536,
    max_gain_db: float = 30.0,
    filter_type = 'bs1770'
) -> np.ndarray:
    """
    OLA分段感知响度匹配（含K-weighting滤波器）
    
    参数：
        audio_a: 被修改音频 (mono)
        audio_b: 参考音频 (mono)
        sr: 采样率
        seg_len: 分段长度
        max_gain_db: 最大允许增益
        
    返回：
        响度匹配后的音频
    """

    assert audio_a.ndim == 1
    assert audio_b.ndim == 1
    assert sr > 0, "采样率必须为正"

    if filter_type == 'bs1770':
        # 使用标准lufs计算方法进行响度匹配
        filters = k_weighting_filter_bs1770(48000)
        audio_a_filtered = apply_k_weighting(librosa.resample(audio_a, orig_sr=sr, target_sr=48000), filters)
        audio_b_filtered = apply_k_weighting(librosa.resample(audio_b, orig_sr=sr, target_sr=48000), filters)
        audio_a_filtered = librosa.resample(audio_a_filtered, orig_sr=48000, target_sr=sr)
        audio_b_filtered = librosa.resample(audio_b_filtered, orig_sr=48000, target_sr=sr)
        print("使用BS.1770标准K-weighting滤波器")
    else:
        # 应用K-weighting滤波器
        b, a = k_weighting_filter_simple(sr)
        audio_a_filtered = lfilter(b, a, audio_a)
        audio_b_filtered = lfilter(b, a, audio_b)
        print("使用简单K-weighting滤波器")


    hop = seg_len // 4
    length = min(len(audio_a), len(audio_b))

    # 转换为float64保证计算精度
    audio_a = audio_a[:length].astype(np.float64)
    audio_b = audio_b[:length].astype(np.float64)

    window = np.hanning(seg_len)
    out = np.zeros(length, dtype=np.float64)
    weight = np.zeros(length, dtype=np.float64)

    max_gain = 10 ** (max_gain_db / 20)

    for start in range(0, length - seg_len + 1, hop):
        end = start + seg_len

        seg_a_f = audio_a_filtered[start:end]
        seg_b_f = audio_b_filtered[start:end]

        seg_a = audio_a[start:end]

        # 计算滤波后的RMS（带epsilon防止除零）
        rms_a = np.sqrt(np.mean(seg_a_f**2) + 1e-12)
        rms_b = np.sqrt(np.mean(seg_b_f**2) + 1e-12)

        if rms_a < 1e-10:
            continue

        gain = rms_b / rms_a
        gain = np.clip(gain, 1.0 / max_gain, max_gain)

        # 应用增益并加窗
        seg_matched = seg_a * gain
        seg_windowed = seg_matched * window

        out[start:end] += seg_windowed
        weight[start:end] += window

    # OLA归一化
    nonzero = weight > 1e-8
    out[nonzero] /= weight[nonzero]

    # 防止数值异常
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    return out.astype(audio_a.dtype)

def k_weighting_filter_bs1770(sr: int):
    """
    返回符合 ITU-R BS.1770 的 K-weighting 滤波器（biquad ×2）
    注意：
        - 系数严格适用于 48kHz
        - 如果 sr != 48000，建议先重采样
    返回：
        [(b_hp, a_hp), (b_shelf, a_shelf)]
    """

    if sr != 48000:
        raise ValueError("K-weighting 标准系数仅适用于 48kHz，请先重采样")

    # --- RLB 高通 ---
    b_hp = np.array([1.0, -2.0, 1.0], dtype=np.float64)
    a_hp = np.array([1.0, -1.99004745483398, 0.99007225036621], dtype=np.float64)

    # --- 高频搁架 ---
    b_shelf = np.array([
        1.53512485958697,
        -2.69169618940638,
        1.19839281085285
    ], dtype=np.float64)

    a_shelf = np.array([
        1.0,
        -1.69065929318241,
        0.73248077421585
    ], dtype=np.float64)

    return (b_hp, a_hp), (b_shelf, a_shelf)

def apply_k_weighting(audio, filters):
    (b_hp, a_hp), (b_shelf, a_shelf) = filters

    y = lfilter(b_hp, a_hp, audio)
    y = lfilter(b_shelf, a_shelf, y)

    return y

def k_weighting_filter_simple(sr: int):
    # 归一化频率计算
    nyq = 0.5 * sr
    w1 = 1500 / nyq       # 1500Hz高通
    w2 = 3800 / nyq       # 3800Hz带阻
    
    # 高通部分 (1500Hz) - 2阶巴特沃斯
    b1, a1 = butter(2, w1, btype='high', analog=False)
    
    # 陷波部分参数 (3800Hz)
    # 模拟陷波滤波器传递函数：H(s) = (s^2 + w2*s + w2^2) / (s^2 + (w2/Q)*s + w2^2)
    # 其中Q=0.5, w2=2*π*3800
    Q = 0.5
    num = [1, 2*np.pi*3800/Q, (2*np.pi*3800)**2]
    den = [1, 2*np.pi*3800/Q, (2*np.pi*3800)**2]
    
    # 双线性变换转换为数字滤波器
    b2, a2 = bilinear(num, den, fs=sr)
    
    # 整体级联
    b = np.convolve(b1, b2)
    a = np.convolve(a1, a2)
    
    # 归一化处理
    gain = 1.0
    b, a = normalize_coeffs_simple(b, a, gain)
    
    return b, a

def normalize_coeffs_simple(b, a, gain=1.0):
    """
    归一化滤波器系数
    参数：
        b: 分子系数
        a: 分母系数
        gain: 增益系数
    返回：
        归一化后的系数
    """
    # 归一化使a[0]=1
    b = b / a[0]
    a = a / a[0]
    
    # 应用增益
    b = b * gain
    
    return b, a



def audio_sync_normalize(wave_path, ref_path, out_path):
    audio_a, sr_a = librosa.load(wave_path, sr=None)
    audio_b, sr_b = librosa.load(ref_path, sr=sr_a)
    assert sr_a == sr_b
    audio_a_matched = loudness_match_ola_lufs(audio_a, audio_b, sr_a)
    soundfile.write(out_path, audio_a_matched, sr_a)

def best_shift(a: List[float], b: List[float]) -> float:
    assert len(a) == len(b)
    d = [ai - bi for ai, bi in zip(a, b)]
    d.sort()
    n = len(d)
    return d[n // 2]

def k_weighting_filter(sr):
    """
    返回 LUFS 使用的 K-weighting 滤波器
    """

    # 高通（去掉低频）
    f0 = 60.0
    Q = 0.5
    b_hp, a_hp = signal.iirfilter(
        2,
        f0 / (sr / 2),
        btype="highpass",
        ftype="butter"
    )

    # 高频提升（模拟人耳敏感区）
    f1 = 1681.974
    Q = 0.707
    gain = 4.0

    b_peak, a_peak = signal.iirpeak(f1 / (sr / 2), Q)
    b_peak *= gain

    return (b_hp, a_hp), (b_peak, a_peak)

def compute_window_volume(audio, sr, window_sec=0.1):
    """
    返回类似 LUFS 的短时响度曲线
    """

    # 1. 频率加权
    (b1, a1), (b2, a2) = k_weighting_filter(sr)

    audio = signal.lfilter(b1, a1, audio)
    audio = signal.lfilter(b2, a2, audio)

    # 2. 分窗口
    win = int(window_sec * sr)
    n = len(audio) // win

    lufs = np.zeros(n, dtype=np.float32)

    for i in range(n):
        seg = audio[i * win:(i + 1) * win]

        # LUFS 核心：能量 -> 对数
        energy = np.mean(seg ** 2)

        if energy < 1e-12:
            lufs[i] = -80.0
        else:
            lufs[i] = -0.691 + 10 * np.log10(energy)

    return lufs

# def compute_window_volume(audio: np.ndarray, sr: int, window_sec: float) -> np.ndarray:
#     """
#     计算单通道音频每个窗口的音量（RMS）

#     参数
#     ----------
#     audio : np.ndarray
#         单通道音频（float32 / float64）
#     sr : int
#         采样率
#     window_sec : float
#         窗口长度（单位：秒）

#     返回
#     ----------
#     np.ndarray
#         每个窗口的音量数组
#     """

#     if audio.ndim != 1:
#         raise ValueError("audio 必须是单通道 numpy 数组")

#     window_size = int(sr * window_sec)
#     if window_size <= 0:
#         raise ValueError("window_sec 太小")

#     num_windows = len(audio) // window_size
#     volumes = np.zeros(num_windows, dtype=np.float32)

#     for i in range(num_windows):
#         start = i * window_size
#         end = start + window_size
#         segment = audio[start:end]

#         # RMS 音量
#         volumes[i] = np.sqrt(np.mean(segment ** 2))

#     return volumes