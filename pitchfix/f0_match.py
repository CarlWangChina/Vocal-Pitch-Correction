from difflib import SequenceMatcher
from scipy.optimize import linear_sum_assignment
import numpy as np

def lyric_similarity(a, b):
    if not a or not b or a == "<unk>" or b == "<unk>":
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def build_similarity_matrix(
    A,
    B,
    max_time_diff=5.0,
    max_length_ratio=0.5,
    time_sigma=2.0
):
    n, m = len(A), len(B)
    S = np.zeros((n, m))

    for i, a in enumerate(A):
        for j, b in enumerate(B):
            # 1. 时间区间距离
            time_dist = interval_distance(a, b)
            if time_dist > max_time_diff:
                continue

            # 2. 片段长度差约束
            if length_diff_ratio(a, b) > max_length_ratio:
                continue

            # 3. 歌词相似度
            lyric_sim = lyric_similarity(a[2], b[2])
            if lyric_sim <= 0:
                continue

            # 4. 时间惩罚（可选但强烈推荐）
            time_weight = np.exp(-time_dist / time_sigma)

            S[i, j] = lyric_sim * time_weight

    return S

def segment_length(seg):
    return seg[1] - seg[0]

def length_diff_ratio(seg_a, seg_b):
    la = segment_length(seg_a)
    lb = segment_length(seg_b)
    return abs(la - lb) / max(la, lb)

def interval_distance(seg_a, seg_b):
    a_start, a_end = seg_a[0], seg_a[1]
    b_start, b_end = seg_b[0], seg_b[1]

    return max(b_start - a_end, a_start - b_end, 0.0)


def match_words(A, B, max_time_diff=2):
    S = build_similarity_matrix(A, B, max_time_diff)

    # 匈牙利算法是“最小化成本”，所以取负
    cost = -S
    row_ind, col_ind = linear_sum_assignment(cost)

    matches = []
    for i, j in zip(row_ind, col_ind):
        if S[i, j] > 0:  # 可以设阈值，如 >0.3
            matches.append({
                "A_index": i,
                "B_index": j,
                "A_word": A[i][2],
                "B_word": B[j][2],
                "A_time": A[i][:2],
                "B_time": B[j][:2],
                "similarity": S[i, j],
                "time_diff": interval_distance(A[i], B[j])
            })
    return matches
