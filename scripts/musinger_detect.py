import numpy as np
import librosa
import pyworld as pw

def detect_multi_f0(frame, sr, f0_min=50, f0_max=800):
    """
    检测一帧中是否存在多个F0（简单版）
    """
    # WORLD F0提取
    _f0, t = pw.dio(frame.astype(np.float64), sr, f0_floor=f0_min, f0_ceil=f0_max)
    f0 = pw.stonemask(frame.astype(np.float64), _f0, t, sr)

    # 去掉无声
    f0 = f0[f0 > 0]

    if len(f0) < 5:
        return False

    # 统计F0分布（聚类判断是否有多个音高）
    hist, bin_edges = np.histogram(f0, bins=20)

    # 找峰值数量
    peaks = (hist > np.max(hist) * 0.3).sum()

    return peaks >= 2


def detect_chorus_per_second(
    audio_path,
    sr=16000,
    threshold_ratio=0.3
):
    """
    每秒判断是否为“合唱/多声部”
    """
    y, sr = librosa.load(audio_path, sr=sr)

    sec_len = sr  # 1秒
    results = []

    for i in range(0, len(y), sec_len):
        frame = y[i:i+sec_len]

        if len(frame) < sr * 0.5:
            break

        # 切成更小帧做统计（提高稳定性）
        sub_frames = np.array_split(frame, 5)

        multi_count = 0

        for sub in sub_frames:
            if detect_multi_f0(sub, sr):
                multi_count += 1

        ratio = multi_count / len(sub_frames)

        is_chorus = ratio > threshold_ratio

        results.append({
            "time": i / sr,
            "chorus": is_chorus,
            "ratio": ratio
        })

    return results


if __name__ == "__main__":
    # res = detect_chorus_per_second("/data/code/PythonProjects/DiffPitcher/dynamic-pitchshift/data/tmp/686815_原唱.mp3")
    res = detect_chorus_per_second("/data/code/PythonProjects/DiffPitcher/dynamic-pitchshift/data/tmp/686815_用户干声.mp3")

    for r in res:
        print(f"{r['time']:.1f}s - chorus={r['chorus']} (ratio={r['ratio']:.2f})")