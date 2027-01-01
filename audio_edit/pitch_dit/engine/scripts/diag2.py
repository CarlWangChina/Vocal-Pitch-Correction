#!/usr/bin/env python3
"""诊断2: latent 统计 + EMA 权重对比 + 条件依赖度。"""
from __future__ import annotations
import sys, json
from pathlib import Path
import numpy as np

ENGINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ENGINE))
sys.path.insert(0, str(ENGINE / "scripts"))

import torch
from eval_audio import build_model, load_cfg, windowed_sample


def stats(t, name, ref):
    t = t.float()
    print(json.dumps({"name": name,
                      "std": round(float(t.std()), 4),
                      "ref_std": round(float(ref.std()), 4),
                      "mean_abs": round(float(t.abs().mean()), 4),
                      "ref_mean_abs": round(float(ref.abs().mean()), 4),
                      "mse_vs_ori": round(float(((t - ref) ** 2).mean()), 5),
                      "cos_vs_ori": round(float(torch.nn.functional.cosine_similarity(
                          t.flatten(), ref.flatten(), dim=0)), 4)}))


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

    stats(flat, "flat_cond", ori)
    stats(ori, "ori_target", ori)

    for name, ckpt in [("model/best", "runs/pitchdit_b2/best.pt"),
                       ("latest/model", "runs/pitchdit_b2/latest.pt")]:
        model, _ = build_model(cfgp, str(ENGINE / ckpt), dev)
        out = model.sample(flat[None], pack[None], mask[None], seed=0)[0]
        stats(out, name, ori)

    # EMA
    ck = torch.load(ENGINE / "runs/pitchdit_b2/latest.pt", map_location="cpu", weights_only=False)
    model, cfg = build_model(cfgp, str(ENGINE / "runs/pitchdit_b2/latest.pt"), dev)
    model.load_state_dict(ck["ema"], strict=True)
    model.eval()
    out = model.sample(flat[None], pack[None], mask[None], seed=0)[0]
    stats(out, "latest/ema", ori)

    # 条件依赖度: out(flat) vs out(zero cond)
    m2, _ = build_model(cfgp, str(ENGINE / "runs/pitchdit_b2/latest.pt"), dev)
    m2.load_state_dict(ck["ema"], strict=True); m2.eval()
    o_flat = m2.sample(flat[None], pack[None], mask[None], seed=0)[0]
    o_zero = m2.sample(torch.zeros_like(flat)[None], torch.zeros_like(pack)[None],
                       mask[None], seed=0)[0]
    print(json.dumps({"cond_dep": round(float(((o_flat - o_zero) ** 2).mean()), 5),
                      "out_std": round(float(o_flat.std()), 4)}))

    # 1-step from data: 用 model 预测 t=0.5 的速度, 看能不能一步接近 ori (检查 fwd 是否学到东西)
    t = torch.full((1,), 0.5, device=dev)
    noise = torch.randn_like(ori[None])
    xt = 0.5 * noise + 0.5 * ori[None]
    with torch.no_grad():
        v = m2(xt, t, flat[None], pack[None], mask[None])
    x0 = xt - 0.5 * v
    stats(x0[0], "fracmap_x0(t=0.5)", ori)


if __name__ == "__main__":
    main()
