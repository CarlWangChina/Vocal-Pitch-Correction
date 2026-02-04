import random
import bisect
import time


# =========================
# 双指针计算次梯度 G(k)
# =========================
def gradient_two_pointer(A, B, k):
    n, m = len(A), len(B)
    g = 0
    j = 0

    for a in A:
        x = a + k

        while j + 1 < m and B[j + 1] <= x:
            j += 1

        if j == m - 1:
            nearest = B[j]
        else:
            # 判断最近邻（避免浮点除法）
            if 2 * x < B[j] + B[j + 1]:
                nearest = B[j]
            else:
                nearest = B[j + 1]

        if x > nearest:
            g += 1
        elif x < nearest:
            g -= 1

    return g


# =========================
# 计算总代价
# =========================
def cost_two_pointer(A, B, k):
    total = 0.0
    j = 0
    m = len(B)

    for a in A:
        x = a + k
        while j + 1 < m and B[j + 1] <= x:
            j += 1

        if j == m - 1:
            total += abs(B[j] - x)
        else:
            if 2 * x < B[j] + B[j + 1]:
                total += abs(B[j] - x)
            else:
                total += abs(B[j + 1] - x)

    return total


# =========================
# 主算法：二分求最优 k
# =========================
def optimal_shift_large_twoptr(A, B, iters=60):
    lo = min(B) - max(A)
    hi = max(B) - min(A)

    for _ in range(iters):
        mid = (lo + hi) / 2
        g = gradient_two_pointer(A, B, mid)

        if g > 0:
            hi = mid
        else:
            lo = mid

    return (lo + hi) / 2


# =========================
# 暴力验证（小规模用）
# =========================
def brute_force(A, B, search_range=(-20, 20), steps=20001):
    best_k = None
    best_cost = float("inf")

    lo, hi = search_range
    for i in range(steps):
        k = lo + (hi - lo) * i / (steps - 1)
        total = 0
        for a in A:
            x = a + k
            j = bisect.bisect_left(B, x)
            cand = []
            if j < len(B): cand.append(abs(B[j] - x))
            if j > 0: cand.append(abs(B[j - 1] - x))
            total += min(cand)

        if total < best_cost:
            best_cost = total
            best_k = k

    return best_k, best_cost

def optimal_shift_bounded(A, B, k_min=-float('inf'), k_max=float('inf'), iters=60):
    # 原始理论边界
    lo = min(B) - max(A)
    hi = max(B) - min(A)

    # 加入用户约束
    lo = max(lo, k_min)
    hi = min(hi, k_max)

    # 如果区间无效，说明约束太强
    if lo > hi:
        raise ValueError("No feasible k in the given bounds")

    for _ in range(iters):
        mid = (lo + hi) / 2
        g = gradient_two_pointer(A, B, mid)

        if g > 0:
            hi = mid
        else:
            lo = mid

    return (lo + hi) / 2

# =========================
# 主测试入口
# =========================
if __name__ == "__main__":

    print("===== 小规模正确性测试 =====")
    A = sorted([0, 1.2, 3.4, 5.9, 7.1])
    B = sorted([2, 4.8, 9.9, 12.9, 34])

    k_opt = optimal_shift_large_twoptr(A, B)
    cost_opt = cost_two_pointer(A, B, k_opt)

    k_brute, cost_brute = brute_force(A, B)

    print(f"算法求得 k = {k_opt:.6f}, cost = {cost_opt:.6f}")
    print(f"暴力求得 k = {k_brute:.6f}, cost = {cost_brute:.6f}")
    print(f"k 误差 = {abs(k_opt - k_brute):.6e}")
    print(f"cost 误差 = {abs(cost_opt - cost_brute):.6e}")

    print("\n===== 大规模性能测试 =====")
    n = 200000
    m = 200000

    A = sorted(random.random() * 10000 for _ in range(n))
    B = sorted(random.random() * 10000 + 500 for _ in range(m))

    start = time.time()
    k_opt = optimal_shift_large_twoptr(A, B)
    cost_opt = cost_two_pointer(A, B, k_opt)
    end = time.time()

    print(f"大规模 n={n}, m={m}")
    print(f"最优 k = {k_opt:.6f}")
    print(f"最小 cost = {cost_opt:.6f}")
    print(f"耗时 {end - start:.3f} 秒")

    print("===== 区间约束测试 =====")
    k_opt = optimal_shift_bounded(A, B, k_max=10)
    cost_opt = cost_two_pointer(A, B, k_opt)

    print("最优 k =", k_opt)
    print("最小 cost =", cost_opt)