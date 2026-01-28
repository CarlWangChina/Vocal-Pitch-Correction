import numpy as np
import librosa
import soundfile as sf
from scipy.signal import get_window


# =========================
# 1. 构建平滑 stretch curve
# =========================

def smoothstep(x):
    return x * x * (3 - 2 * x)


def build_stretch_curve(segments, sr, transition=0.05):
    """
    segments: [(t0, s0), (t1, s1), ...]
    transition: 过渡区宽度（秒）
    返回：stretch(t) 函数
    """
    times = np.array([t for t, _ in segments])
    scales = np.array([s for _, s in segments])

    def stretch(t):
        if t <= times[0]:
            return scales[0]
        if t >= times[-1]:
            return scales[-1]

        i = np.searchsorted(times, t) - 1
        t0, t1 = times[i], times[i + 1]
        s0, s1 = scales[i], scales[i + 1]

        # 过渡区
        if t1 - t0 < 2 * transition:
            return s0

        if t < t1 - transition:
            return s0
        if t > t1 + transition:
            return s1

        # smooth transition
        x = (t - (t1 - transition)) / (2 * transition)
        x = np.clip(x, 0, 1)
        return s0 + (s1 - s0) * smoothstep(x)

    return stretch


# =========================
# 2. Pitch mark 检测
# =========================

def detect_pitch_marks(x, sr, fmin=60, fmax=400):
    """
    使用 pyin 得到 f0，再转换为 pitch marks
    """
    f0, voiced, _ = librosa.pyin(
        x,
        fmin=fmin,
        fmax=fmax,
        sr=sr,
        frame_length=2048,
        hop_length=256,
    )

    times = librosa.frames_to_time(np.arange(len(f0)), sr=sr, hop_length=256)
    pitch_marks = []

    for i in range(len(f0) - 1):
        if np.isnan(f0[i]) or np.isnan(f0[i + 1]):
            continue

        period = sr / f0[i]
        t = times[i]
        sample = int(t * sr)
        pitch_marks.append(sample)

    return np.array(pitch_marks, dtype=int)


# =========================
# 3. PSOLA 核心
# =========================

def psola_time_stretch(x, sr, segments):
    stretch_fn = build_stretch_curve(segments, sr)

    pitch_marks = detect_pitch_marks(x, sr)
    if len(pitch_marks) < 2:
        raise RuntimeError("Not enough pitch marks")

    # 估算输出长度
    est_len = int(len(x) * max(s for _, s in segments) * 1.2)
    y = np.zeros(est_len)

    window_cache = {}

    out_pos = 0.0

    for i in range(len(pitch_marks) - 1):
        p0 = pitch_marks[i]
        p1 = pitch_marks[i + 1]
        T = p1 - p0
        if T <= 0:
            continue

        t = p0 / sr
        s = stretch_fn(t)

        # 限制变化率，防止抖动
        s = np.clip(s, 0.5, 2.0)

        synth_hop = T * s

        frame_len = 2 * T
        if frame_len not in window_cache:
            window_cache[frame_len] = get_window("hann", frame_len, fftbins=False)

        win = window_cache[frame_len]

        start = p0 - T
        end = p0 + T
        if start < 0 or end > len(x):
            continue

        frame = x[start:end] * win

        out_i = int(out_pos)
        y[out_i - T : out_i + T] += frame

        out_pos += synth_hop

    return y[: int(out_pos + 2 * T)]


# =========================
# 4. 示例主程序
# =========================

if __name__ == "__main__":
    x, sr = librosa.load("input.wav", sr=None, mono=True)

    segments = [
        (0.0, 1.0),
        (2.0, 0.9),
        (4.0, 1.1),
        (6.0, 1.0),
    ]

    y = psola_time_stretch(x, sr, segments)

    sf.write("output.wav", y, sr)
