#!/usr/bin/env python3
"""诊断5: 采样方案修正。

发现: 训练 t ~ sigmoid(N(0,1)) 集中在 0.2-0.8, 几乎见不到 t>0.95。
turbo 8 步表从 t=1.0 起步 → 模型在 t=1 处的速度全是外推垃圾, 轨迹被污染
(实测 8 步 RMS 0.158 > 单步 x0hat@t=.5 的 0.079)。
因为 v = noise - data 且 x_t = t·noise + (1-t)·data ⇒ x0_hat = x_t - t·v(x_t) 可直接用。
"""
from __future__ import annotations
import sys, json
from pathlib import Path
import numpy as np

ENGINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ENGINE))
sys.path.insert(0, str(ENGINE / "scripts"))

import torch
from eval_audio import build_model, load_cfg


def report(tag, out, ori, flat):
    mse = float(((out - ori) ** 2).mean())
    base = float(((flat - ori) ** 2).mean())
    cos = float(torch.nn.functional.cosine_similarity(out.flatten(), ori.flatten(), dim=0))
    print(json.dumps({"tag": tag, "mse": round(mse, 5), "ratio": round(mse / base, 4),
                      "cos": round(cos, 4)}), flush=True)


def x0hat(model, xt, t, flat, pack, mask, dev):
    tt = torch.full((xt.shape[0],), float(t), device=dev)
    v = model(xt, tt, flat, pack, mask)
    return xt - float(t) * v


def main():
    sid = sys.argv[1]
    dev = "cuda:0"
    cfgp = str(ENGINE / "configs/pitchdit_batch1.yaml")
    root = Path(load_cfg(cfgp)["data"]["root"])
    z = np.load(root / sid / "pair.npz")
    W = 600
    flat = torch.from_numpy(z["flat_latent"][:W]).to(dev)[None]
    ori = torch.from_numpy(z["ori_latent"][:W]).to(dev)[None]
    pack = torch.from_numpy(z["f0_pack"][:W]).to(dev)[None]
    mask = torch.from_numpy(z["chunk_mask"][:W]).to(dev)[None]

    model, _ = build_model(cfgp, str(ENGINE / "runs/pitchdit_b2/best.pt"), dev)
    g = torch.Generator(device=dev).manual_seed(0)
    noise = torch.randn(flat.shape, generator=g, device=dev)

    with torch.no_grad():
        # (a) 1 步 x0hat, 起点用 flat 当数据先验: x_t = t*noise + (1-t)*flat
        for t in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
            xt = t * noise + (1 - t) * flat
            out = x0hat(model, xt, t, flat, pack, mask, dev)
            report(f"x0hat_t{t}_prior_flat", out, ori, flat)

        # (b) 无先验: x_t = t*noise + (1-t)*0  (纯噪声, t<1)
        for t in [0.5, 0.7]:
            out = x0hat(model, t * noise, t, flat, pack, mask, dev)
            report(f"x0hat_t{t}_prior_zero", out, ori, flat)

        # (c) 迭代精化: t 递减, 每步 x0 = xt - t*v, 再 xt' = t'*noise + (1-t')*x0
        for sched in [[0.8, 0.6, 0.4, 0.2], [0.7, 0.5, 0.3], [0.6, 0.4, 0.2],
                      [0.8, 0.65, 0.5, 0.35, 0.2], [0.5, 0.3, 0.1, 0.0]]:
            x0 = flat.clone()
            for t in sched:
                xt = t * noise + (1 - t) * x0
                x0 = x0hat(model, xt, t, flat, pack, mask, dev)
            report(f"iter_{sched}", x0, ori, flat)

        # (d) 无噪声单步 (t=0 的极限): 直接 v = x0 - data... 用一个固定 t=0.4 的 x_t
        # (e) 多噪声平均 (8 个 noise, t=0.5 单步)
        acc = 0
        for k in range(4):
            nk = torch.randn(flat.shape, device=dev)  # 不需要可复现
            xt = 0.5 * nk + 0.5 * flat
            acc = acc + x0hat(model, xt, 0.5, flat, pack, mask, dev)
        report("avg4_noise_t0.5", acc / 4, ori, flat)


if __name__ == "__main__":
    main()
