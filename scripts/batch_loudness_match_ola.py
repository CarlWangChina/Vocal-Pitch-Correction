import os
import numpy as np
import soundfile
import librosa
from multiprocessing import Pool, cpu_count
from scipy.signal import lfilter, butter, bilinear


def loudness_match_ola(
    audio_a: np.ndarray,
    audio_b: np.ndarray,
    sr: int,
    seg_len: int = 65536,
    max_gain_db: float = 30.0,
):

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

        rms_a = np.sqrt(np.mean(seg_a**2) + 1e-12)
        rms_b = np.sqrt(np.mean(seg_b**2) + 1e-12)

        if rms_a < 1e-10:
            continue

        gain = rms_b / rms_a
        gain = np.clip(gain, 1.0 / max_gain, max_gain)

        seg_matched = seg_a * gain
        seg_windowed = seg_matched * window

        out[start:end] += seg_windowed
        weight[start:end] += window

    nonzero = weight > 1e-8
    out[nonzero] /= weight[nonzero]

    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    return out.astype(audio_a.dtype)


def loudness_match_ola_lufs(
    audio_a: np.ndarray,
    audio_b: np.ndarray,
    sr: int,
    seg_len: int = 65536,
    max_gain_db: float = 30.0,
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

    # 应用K-weighting滤波器
    b, a = k_weighting_filter_simple(sr)
    audio_a_filtered = lfilter(b, a, audio_a)
    audio_b_filtered = lfilter(b, a, audio_b)

    # 使用标准lufs计算方法进行响度匹配
    # filters = k_weighting_filter_bs1770(48000)
    # audio_a_filtered = apply_k_weighting(librosa.resample(audio_a, orig_sr=sr, target_sr=48000), filters)
    # audio_b_filtered = apply_k_weighting(librosa.resample(audio_b, orig_sr=sr, target_sr=48000), filters)
    # audio_a_filtered = librosa.resample(audio_a_filtered, orig_sr=48000, target_sr=sr)
    # audio_b_filtered = librosa.resample(audio_b_filtered, orig_sr=48000, target_sr=sr)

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


def process_song_all_tonal(song_id):

    ref_audio_path = f"/data/nfs/separate/vocal/{song_id}-干声.mp3"
    audio_ref, _ = librosa.load(ref_audio_path, mono=True, sr=32000)

    for shift in range(-12, 13):

        audio_path = f"/data/code/PythonProjects/DiffPitcher/outputs/separate-vocal/result-old/{song_id}_vocal_{shift}.mp3"
        normal_path = f"/data/code/PythonProjects/DiffPitcher/outputs/separate-vocal/test/lufs滤波器/{song_id}_vocal_{shift}.mp3"

        # if os.path.exists(normal_path):
        #     continue

        os.makedirs(os.path.dirname(normal_path), exist_ok=True)

        print("process:", audio_path)

        audio_ori, sr = librosa.load(audio_path, mono=True, sr=32000)

        audio_matched = loudness_match_ola_lufs(audio_ori, audio_ref, sr)

        soundfile.write(normal_path, audio_matched, sr)


# def process_song_all_tonal(song_id):

#     ref_audio_path = f"/data/nfs/separate/vocal/{song_id}-干声.mp3"
#     audio_ref, _ = librosa.load(ref_audio_path, mono=True, sr=32000)

#     for shift in range(-12, 13):

#         audio_path = f"/data/code/PythonProjects/DiffPitcher/outputs/separate-vocal/result-old/{song_id}_vocal_{shift}.mp3"
#         normal_path = f"/data/code/PythonProjects/DiffPitcher/outputs/separate-vocal/test/直接按rms响度匹配/{song_id}_vocal_{shift}.mp3"
#         ori_path = f"/data/code/PythonProjects/DiffPitcher/outputs/separate-vocal/test/原音频/{song_id}_vocal_{shift}.mp3"

#         os.system(f"cp {audio_path} {ori_path}")

#         if os.path.exists(normal_path):
#             continue

#         os.makedirs(os.path.dirname(normal_path), exist_ok=True)

#         print("process:", audio_path)

#         audio_ori, sr = librosa.load(audio_path, mono=True, sr=32000)

#         audio_matched = loudness_match_ola(audio_ori, audio_ref, sr)

#         soundfile.write(normal_path, audio_matched, sr)

def get_song_ids():

    for file in os.listdir("/data/nfs/separate/vocal/"):
        if file.endswith(".mp3"):
            yield int(file.split("-")[0])


def main():

    song_ids = list(get_song_ids())

    workers = min(cpu_count(), 32)   # 防止IO瓶颈

    print("workers:", workers)

    with Pool(workers) as pool:
        for _ in pool.imap_unordered(process_song_all_tonal, song_ids):
            pass


if __name__ == "__main__":
    # main()
    process_song_all_tonal(457524)
    process_song_all_tonal(453841)