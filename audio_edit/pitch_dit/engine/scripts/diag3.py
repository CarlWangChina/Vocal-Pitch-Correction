#!/usr/bin/env python3
"""诊断3: 采样方案对照（latent MSE vs ori，快）。
当前 8 步 turbo 表结果比"t=0.5 单步"差很多 → 怀疑起点/调度与训练分布不匹配
(训练 t~sigmoid(N(0,1)) 集中在 0.3-0.7，几乎见不到 t>0.9)。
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
    print(json.dumps({"tag": tag, "mse": round(mse, 5), "base": round(base, 5),
                      "ratio": round(mse / base, 4), "cos": round(cos, 4)}), flush=True)


def euler(model, x, t0, t1, n, flat, pack, mask, dev):
    """from t0 down to t1, n uniform steps."""
    ts = np.linspace(t0, t1, n + 1)
    for i in range(n):
        tc = float(ts[i]); tn = float(ts[i + 1])
        tt = torch.full((1,), tc, device=dev)
        v = model(x[None], tt, flat[None], pack[None], mask[None])[0]   # (T,64)
        x = x - (tc - tn) * v
    return x


def main():
    sid = sys.argv[1]
    dev = "cuda:0"
    cfgp = str(ENGINE / "configs/pitchdit_batch1.yaml")
    root = Path(load_cfg(cfgp)["data"]["root"])
    z = np.load(root / sid / "pair.npz")
    flat = torch.from_numpy(z["flat_latent"][:600]).to(dev)
    ori = torch.from_numpy(z["ori_latent"][:600]).to(dev)
    pack = torch.from_numpy(z["f0_pack"][:600]).to(dev)
    mask = torch.from_numpy(z["chunk_mask"][:600]).to(dev)

    for ckname in ["best", "latest/model"]:
        ck = "runs/pitchdit_b2/best.pt" if ckname == "best" else "runs/pitchdit_b2/latest.pt"
        model, _ = build_model(cfgp, str(ENGINE / ck), dev)
        print("===", ckname, "===", flush=True)
        report("flat_only", flat, ori, flat)

        g = torch.Generator(device=dev).manual_seed(0)
        noise = torch.randn(flat.shape, generator=g, device=dev)

        # (a) 标准: 从 t=1 起 pure noise, 8 步 turbo 表
        report("std8_t1", model.sample(flat[None], pack[None], mask[None], seed=0)[0], ori, flat)

        # (b) 起点 t0, x = t0*noise + (1-t0)*flat (用条件当数据先验), 退火到 0
        for t0 in [0.5, 0.6, 0.7, 0.8]:
            for n in [1, 2, 4]:
                x = t0 * noise + (1 - t0) * flat
                out = euler(model, x, t0, 0.0, n, flat, pack, mask, dev)
                report(f"prior_t0={t0}_n={n}", out, ori, flat)

        # (c) 从 t=1 起但只在训练见过的区间积分: 1 -> 0.7 用大步? 先 1->0.7 直线插值
        for n in [4, 8]:
            ts = np.linspace(1.0, 0.7, n + 1)
            x = noise.clone()
            for i in range(n):
                tc, tn = float(ts[i]), float(ts[i + 1])
                v = model(x[None], torch.full((1,), tc, device=dev), flat[None], pack[None], mask[None])[0]
                x = x - (tc - tn) * v
            out = euler(model, x, 0.7, 0.0, 4, flat, pack, mask, dev)
            report(f"t1to0.7_n{n}_then4", out, ori, flat)

        # (d) 多 seed 看方差 (std8)
        for s in [1, 2]:
            report(f"std8_seed{s}", model.sample(flat[None], pack[None], mask[None], seed=s)[0], ori, flat)


if __name__ == "__main__":
    main()
