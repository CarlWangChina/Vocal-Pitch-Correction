import bisect


def max_inliers_shift_bounded(A, B, tau, k_min, k_max):
    """
    在 k ∈ [k_min, k_max] 内，找到使匹配点数最多的平移量

    返回:
        best_k        最优平移
        max_inliers   最大匹配点数
    """
    A = sorted(A)
    B = sorted(B)

    events = []

    for a in A:
        # 只考虑可能匹配到的 B
        left_val = a + k_min - tau
        right_val = a + k_max + tau

        l = bisect.bisect_left(B, left_val)
        r = bisect.bisect_right(B, right_val)

        for j in range(l, r):
            start = B[j] - a - tau
            end = B[j] - a + tau

            # 与全局 k 范围求交
            if end < k_min or start > k_max:
                continue

            start = max(start, k_min)
            end = min(end, k_max)

            events.append((start, 1))   # 区间开始
            events.append((end, -1))    # 区间结束

    if not events:
        return k_min, 0

    # 扫描线
    events.sort(key=lambda x: (x[0], -x[1]))

    cur = 0
    max_cover = 0
    best_k = k_min

    for pos, delta in events:
        cur += delta
        if cur > max_cover:
            max_cover = cur
            best_k = pos

    return best_k, max_cover


# =========================
# 验证函数
# =========================
def count_inliers(A, B, k, tau):
    count = 0
    j = 0
    m = len(B)

    for a in A:
        x = a + k
        while j + 1 < m and B[j + 1] <= x:
            j += 1

        ok = False
        if j < m and abs(B[j] - x) <= tau:
            ok = True
        if j + 1 < m and abs(B[j + 1] - x) <= tau:
            ok = True

        if ok:
            count += 1

    return count


# =========================
# 示例
# =========================
if __name__ == "__main__":
    A = [0, 1.2, 3.4, 5.9, 7.1, 50]
    B = [2, 4.8, 9.9, 12.9, 34]

    tau = 1.5
    k_min = -5
    k_max = 10   # 限制最大平移

    k, inliers = max_inliers_shift_bounded(A, B, tau, k_min, k_max)
    real = count_inliers(A, B, k, tau)

    print("限制区间:", (k_min, k_max))
    print("最佳 k =", k)
    print("最大匹配数 =", inliers)
    print("验证匹配数 =", real)
