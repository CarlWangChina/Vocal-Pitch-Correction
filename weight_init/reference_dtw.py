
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
    return_avg_cost=False,
    segments=None,
    debug_probe=None
):
    # ---------------------------------
    # 1. 复制数据 + 降精度（不修改原数据）
    # ---------------------------------
    wav = wav_tensor.astype(np.float32, copy=True)
    ref = ref_tensor.astype(np.float32, copy=True)

    # ---------------------------------
    # 2. 归一化（用于快速 cosine）
    # ---------------------------------
    wav /= np.linalg.norm(wav, axis=1, keepdims=True) + 1e-8
    ref /= np.linalg.norm(ref, axis=1, keepdims=True) + 1e-8

    # ---------------------------------
    # 3. 计算 cosine 距离矩阵
    # ---------------------------------
    C = 1.0 - np.dot(wav, ref.T)   # shape: (N, M)

    # ---------------------------------
    # 4. 计算 DTW band 限制
    # ---------------------------------
    max_shift_frames = int(max_shift_sec / frame_hop_sec)
    N, M = C.shape
    max_shift_frames = max(max_shift_frames, abs(N - M))

    # ---------------------------------
    # 5. 执行 DTW
    # ---------------------------------
    D, wp = librosa.sequence.dtw(
        C=C,
        global_constraints=True,
        band_rad=max_shift_frames
    )

    # 路径从起点开始
    wp = wp[::-1]

    # ---------------------------------
    # 6. 生成 wav -> ref 映射
    # ---------------------------------
    wav_time_map = np.full(N, -1, dtype=np.int32)

    for i, j in wp:
        if wav_time_map[i] == -1:
            wav_time_map[i] = j

    # forward fill
    last = 0
    for i in range(N):
        if wav_time_map[i] == -1:
            wav_time_map[i] = last
        else:
            last = wav_time_map[i]

    # ---------------------------------
    # 7. 计算整体平均 cost
    # ---------------------------------
    avg_cost = float(D[-1, -1] / len(wp))

    # ---------------------------------
    # 8. 计算区间 cost
    # ---------------------------------
    segment_costs = None
    debug_probe_costs = None

    if segments is not None:

        seg_frames = []

        # ---- 秒 → 帧，并处理非法区间 ----
        for b, e in segments:

            # begin > end 自动修正
            if b > e:
                b, e = e, b

            bf = int(b / frame_hop_sec)
            ef = int(e / frame_hop_sec)

            # clamp 到合法范围
            bf = max(0, bf)
            ef = min(N - 1, ef)

            if bf > ef:
                seg_frames.append(None)
            else:
                seg_frames.append((bf, ef))

        # 初始化
        seg_sum = [0.0] * len(seg_frames)
        seg_cnt = [0] * len(seg_frames)

        # 遍历 DTW 路径
        for i, j in wp:

            cost = float(C[i, j])   # 单步 cost（不是累计 cost）

            for k, seg in enumerate(seg_frames):

                if seg is None:
                    continue

                b, e = seg

                if b <= i <= e:
                    seg_sum[k] += cost
                    seg_cnt[k] += 1

        # ---- 生成结果（没有匹配返回 -1）----
        segment_costs = [
            float(seg_sum[k] / seg_cnt[k]) if seg_cnt[k] > 0 else -1.0
            for k in range(len(seg_frames))
        ]

    if debug_probe is not None:

        seg_frames = []

        # ---- 秒 → 帧，并处理非法区间 ----
        for b, e in debug_probe:

            # begin > end 自动修正
            if b > e:
                b, e = e, b

            bf = int(b / frame_hop_sec)
            ef = int(e / frame_hop_sec)

            # clamp 到合法范围
            bf = max(0, bf)
            ef = min(N - 1, ef)

            if bf > ef:
                seg_frames.append(None)
            else:
                seg_frames.append((bf, ef))

        # 初始化
        seg_sum = [0.0] * len(seg_frames)
        seg_cnt = [0] * len(seg_frames)

        # 遍历 DTW 路径
        for i, j in wp:

            cost = float(C[i, j])   # 单步 cost（不是累计 cost）

            for k, seg in enumerate(seg_frames):

                if seg is None:
                    continue

                b, e = seg

                if b <= i <= e:
                    seg_sum[k] += cost
                    seg_cnt[k] += 1

        # ---- 生成结果（没有匹配返回 -1）----
        debug_probe_costs = [
            float(seg_sum[k] / seg_cnt[k]) if seg_cnt[k] > 0 else -1.0
            for k in range(len(seg_frames))
        ]
    # ---------------------------------
    # 9. 返回结果（FastAPI 安全）
    # ---------------------------------
    if return_avg_cost:
        return wav_time_map.tolist(), avg_cost, segment_costs, debug_probe_costs
    else:
        return wav_time_map.tolist(), segment_costs, debug_probe_costs

