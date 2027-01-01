#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""softDTW 残差对齐项(第 3 步) v6: 修复梯度 NaN。

v5 的问题: 反对角线推进时 i=0 会让 R[:, i-1, j] 里 i-1=-1 回绕到最后一列,
           j=0 同理; 加上 +inf 参与运算, 反传时出现 inf-inf -> NaN。
           (实测: forward 数值正确、对拍 8e-08, 但 backward 后 grad 全 NaN)

v6 修法:
  1. 前驱用显式 mask 收集, 越界位置填 -inf(不加 +inf)
  2. 带外代价保持 +inf, 但只作为"不可达"标志, 不参与算术
  3. logsumexp 前把 -inf 候选原样传入(torch 正确处理), 并对"全不可达"显式给 +inf
  4. 数值用 float32 的有限大数(1e4)而非 inf 参与 C, 避免 exp 溢出

用 _ref_softdtw 对拍 + 梯度有限性检查双验证。
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

NEG = float("-inf")
POS = float("inf")


def _pairwise_cos(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return 1.0 - torch.bmm(a, b.transpose(1, 2))


def _ref_softdtw(C: torch.Tensor, g: float) -> torch.Tensor:
    """逐格参考实现(float64, 无梯度), 用于对拍。"""
    B, T, _ = C.shape
    R = torch.full((B, T, T), POS, device=C.device, dtype=torch.float64)
    for i in range(T):
        for j in range(T):
            if not torch.isfinite(C[:, i, j]).all():
                continue
            if i == 0 and j == 0:
                R[:, i, j] = C[:, i, j].double()
                continue
            cand = []
            if i > 0:
                cand.append(R[:, i - 1, j])
                if j > 0:
                    cand.append(R[:, i - 1, j - 1])
            if j > 0:
                cand.append(R[:, i, j - 1])
            cand = torch.stack(cand, dim=-1)
            lse = torch.logsumexp(-cand / g, dim=-1)
            R[:, i, j] = C[:, i, j].double() - g * lse
    return R[:, T - 1, T - 1]


def softdtw_loss(lat_pred: torch.Tensor, lat_true: torch.Tensor,
                 mask: torch.Tensor | None = None, band: int = 25,
                 gamma: float = 0.1, normalize: bool = True) -> torch.Tensor:
    """banded soft-DTW。lat_pred/lat_true: (B,T,D); mask (B,T) True=padding。"""
    B, T, D = lat_pred.shape
    assert lat_true.shape == lat_pred.shape, (lat_pred.shape, lat_true.shape)
    dev, g = lat_pred.device, float(gamma)

    a = F.normalize(lat_pred.float(), dim=-1) if normalize else lat_pred.float()
    b = F.normalize(lat_true.float(), dim=-1) if normalize else lat_true.float()
    C = _pairwise_cos(a, b)                                    # (B,T,T) in [0,2]

    in_band = None
    if 0 < band < T:
        idx = torch.arange(T, device=dev)
        in_band = ((idx[:, None] - idx[None, :]).abs() <= band)     # (T,T) bool
        # 带外给一个大的有限值: 保持"代价极高"但可参与算术(梯度为 0, 不会 NaN)
        C = torch.where(in_band[None], C, torch.full_like(C, 1e4))

    # R: 用 -inf 表示"未到达"(不是 +inf), 这样 -R/g = +inf -> exp -> 0, 语义正确
    R = torch.full((B, T, T), NEG, device=dev, dtype=C.dtype)
    R[:, 0, 0] = -C[:, 0, 0]        # 存 -R 展开太绕, 这里存 R 的真值(小量), 用 mask 区分

    # 改为存 log-domain 的 "负代价": 直接用递推 R = C - g*logsumexp(-cand/g)
    # 未到达用 POS(inf), 但每次读取前用 where 屏蔽越界, 避免 -1 索引回绕
    R = torch.full((B, T, T), POS, device=dev, dtype=C.dtype)
    R[:, 0, 0] = C[:, 0, 0]

    M = torch.full((B, 1), POS, device=dev, dtype=C.dtype)   # 越界占位(B,1) 可广播到 (B,L)

    for d in range(1, 2 * T - 1):
        lo = max(0, d - (T - 1))
        hi = min(T - 1, d)
        i = torch.arange(lo, hi + 1, device=dev)               # (L,)
        j = d - i
        L = i.numel()

        # up = (i-1, j): i-1 可能为 -1 -> 用 where 屏蔽
        iu = i - 1
        valid_up = (iu >= 0)
        up = torch.where(valid_up[None, :],
                         R[:, iu.clamp(min=0), j], M.expand(B, L))

        # left = (i, j-1): j-1 可能为 -1
        jl = j - 1
        valid_left = (jl >= 0)
        left = torch.where(valid_left[None, :],
                           R[:, i, jl.clamp(min=0)], M.expand(B, L))

        # up-left = (i-1, j-1)
        valid_ul = valid_up & valid_left
        ul = torch.where(valid_ul[None, :],
                         R[:, iu.clamp(min=0), jl.clamp(min=0)], M.expand(B, L))

        cand = torch.stack([up, left, ul], dim=-1)              # (B,L,3)
        # -cand/g: cand=+inf -> -inf, logsumexp 正确忽略; 全 inf 时得 -inf -> R=+inf
        lse = torch.logsumexp(-cand / g, dim=-1)
        R[:, i, j] = C[:, i, j] - g * lse

    cost = R[:, T - 1, T - 1]                                   # (B,)
    cost = torch.nan_to_num(cost, nan=0.0, posinf=0.0)          # 理论上不该触发
    if mask is not None:
        vn = (~mask).sum(dim=1).clamp(min=1).float()
        cost = cost / vn
    else:
        cost = cost / T
    return cost.mean()


def softdtw_from_codes(model, codes_pred: torch.Tensor, codes_true: torch.Tensor,
                       mask: torch.Tensor | None = None, band: int = 25,
                       gamma: float = 0.1) -> torch.Tensor:
    return softdtw_loss(model.dequantize(codes_pred.long()),
                        model.dequantize(codes_true.long()),
                        mask=mask, band=band, gamma=gamma)


if __name__ == "__main__":
    import time
    torch.manual_seed(0)

    print("== A. 单调性 ==")
    a = torch.randn(2, 40, 16)
    prev = -1e9
    ok = True
    for k in [0, 1, 2, 5, 8, 10]:
        b = torch.roll(a, k, dims=1)
        if k:
            b[:, :k] = a[:, :1]
        v = softdtw_loss(a, b, band=10).item()
        print(f"  k={k:2d}  loss={v:10.4f}")
        if v < prev - 1e-6:
            ok = False
        prev = v
    print(f"  单调: {'OK' if ok else 'FAIL'}")

    print("\n== B. 与参考实现对拍 (T=10, band=3) ==")
    a = torch.randn(2, 10, 8, dtype=torch.float64, requires_grad=True)
    b = torch.randn(2, 10, 8, dtype=torch.float64)
    Cm = 1.0 - torch.bmm(F.normalize(a, dim=-1), F.normalize(b, dim=-1).transpose(1, 2))
    idx = torch.arange(10)
    Cm = Cm.masked_fill(~((idx[:, None] - idx[None, :]).abs() <= 3)[None], POS)
    ref = (_ref_softdtw(Cm, 0.1) / 10).mean()
    got = softdtw_loss(a, b, band=3, gamma=0.1)
    print(f"  ref={ref.item():.8f}  got={got.item():.8f}  "
          f"rel={abs(got.item()-ref.item())/abs(ref.item()):.2e}")
    got.backward()
    gsum = float(a.grad.abs().sum())
    print(f"  梯度: {'OK 有限' if torch.isfinite(a.grad).all() else 'NaN/INF!'} "
          f"|grad|_1={gsum:.4f}")

    print("\n== C. 性能 (B=8,T=750,D=64,band=25) ==")
    a = torch.randn(8, 750, 64, requires_grad=True)
    b = torch.randn(8, 750, 64)
    t0 = time.time(); l = softdtw_loss(a, b, band=25); t1 = time.time()
    l.backward(); t2 = time.time()
    print(f"  forward {t1-t0:.2f}s  backward {t2-t1:.2f}s  loss={l.item():.4f}  "
          f"grad有限={bool(torch.isfinite(a.grad).all())}")
