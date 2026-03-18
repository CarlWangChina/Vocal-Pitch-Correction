
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt
import librosa
import numpy as np

def plot_dtw(dist_mtx, path, out_path=None):
    plt.figure(figsize=(20, 20))

    # 距离矩阵热力图
    plt.imshow(dist_mtx.T, origin='lower', aspect='auto', cmap='magma')
    plt.colorbar(label="Cosine Distance")

    # DTW路径
    path = np.array(path)
    plt.plot(path[:, 0], path[:, 1], color='cyan', linewidth=1)

    plt.xlabel("Wav Frames")
    plt.ylabel("Ref Frames")
    plt.title("DTW Alignment Path")
    
    if out_path:
        plt.savefig(out_path, dpi=200, bbox_inches='tight')
    else:
        plt.show()

    plt.close()

def dtw_upsample(dtw_list):
    # 把网格放大两倍
    res = []
    for i in range(len(dtw_list)):
        res.append(dtw_list[i]*2)
        res.append(dtw_list[i]*2 + 1)
    return res

def cdist_cosine_windowed(A, B, max_shift_frames):
    """
    只计算 |i-j| <= max_shift_frames 区域内的 cosine 距离
    其它位置为 +inf

    A: (N, D)
    B: (M, D)
    """
    N, D = A.shape
    M = B.shape[0]

    # 归一化（cosine距离 = 1 - dot）
    A_norm = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-8)
    B_norm = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-8)

    # 直接初始化为 inf
    dist = np.full((N, M), np.inf, dtype=np.float32)

    for i in range(N):
        j_start = max(0, i - max_shift_frames)
        j_end   = min(M, i + max_shift_frames + 1)

        # 向量化计算这一行窗口内的点积
        dots = B_norm[j_start:j_end] @ A_norm[i]
        dist[i, j_start:j_end] = 1.0 - dots

    return dist

def get_dtw(wav_tensor_path, ref_tensor_path, max_shift_sec=10.0, frame_hop_sec=0.02):
    wav_tensor = np.load(wav_tensor_path, allow_pickle=True)
    ref_tensor = np.load(ref_tensor_path, allow_pickle=True)
    return get_dtw_vec(wav_tensor, ref_tensor, max_shift_sec, frame_hop_sec)

def get_dtw_vec(wav_tensor,
                ref_tensor,
                max_shift_sec=3,
                frame_hop_sec=0.02,
                return_avg_cost=False):

    max_shift_frames = int(max_shift_sec / frame_hop_sec)

    N = len(wav_tensor)
    M = len(ref_tensor)

    # 保证终点在band内
    max_shift_frames = max(max_shift_frames, abs(N - M))

    D, wp = librosa.sequence.dtw(
        X=wav_tensor.T,
        Y=ref_tensor.T,
        metric="cosine",
        band_rad=max_shift_frames
    )

    # -------- 关键：恢复旧格式 --------
    wav_time_map = np.full(N, -1, dtype=np.int32)

    # wp 是从终点往回的，需要翻转
    wp = wp[::-1]

    for i, j in wp:
        if wav_time_map[i] == -1:
            wav_time_map[i] = j

    # 填补空洞（前向填充）
    last = 0
    for i in range(N):
        if wav_time_map[i] == -1:
            wav_time_map[i] = last
        else:
            last = wav_time_map[i]

    if return_avg_cost:
        avg_cost = D[-1, -1] / len(wp)
        return wav_time_map.tolist(), avg_cost
    else:
        return wav_time_map.tolist()

def get_dtw_vec_fast(
    wav_tensor,
    ref_tensor,
    max_shift_sec=3,
    frame_hop_sec=0.02,
    return_avg_cost=False
):
    # ---- 1. 降精度（关键）----
    wav = wav_tensor.astype(np.float32, copy=True)
    ref = ref_tensor.astype(np.float32, copy=True)

    # ---- 2. 归一化（cosine优化）----
    # cosine = dot / (||x|| ||y||)
    # 归一化后 → cosine = dot
    wav /= np.linalg.norm(wav, axis=1, keepdims=True) + 1e-8
    ref /= np.linalg.norm(ref, axis=1, keepdims=True) + 1e-8

    # ---- 3. 预计算距离矩阵（核心优化）----
    # cosine distance = 1 - dot
    C = 1.0 - np.dot(wav, ref.T)   # (N, M)

    # ---- 4. band限制 ----
    max_shift_frames = int(max_shift_sec / frame_hop_sec)
    N, M = C.shape
    max_shift_frames = max(max_shift_frames, abs(N - M))

    # ---- 5. DTW（直接用C）----
    D, wp = librosa.sequence.dtw(
        C=C,
        global_constraints=True,
        band_rad=max_shift_frames
    )

    # ---- 6. 路径处理----
    wav_time_map = np.full(N, -1, dtype=np.int32)

    wp = wp[::-1]

    for i, j in wp:
        if wav_time_map[i] == -1:
            wav_time_map[i] = j

    # forward fill（优化成向量版）
    mask = wav_time_map == -1
    idx = np.where(~mask, np.arange(N), 0)
    np.maximum.accumulate(idx, out=idx)
    wav_time_map = wav_time_map[idx]

    if return_avg_cost:
        avg_cost = D[-1, -1] / len(wp)
        return wav_time_map.tolist(), avg_cost
    else:
        return wav_time_map.tolist()