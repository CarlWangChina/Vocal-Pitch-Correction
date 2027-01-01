#!/usr/bin/env python3
"""诊断2b: EMA 是否可用（键数量/前缀），并测 1-step 与条件依赖。"""
from __future__ import annotations
import sys, json
from pathlib import Path
import numpy as np

ENGINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ENGINE))
sys.path.insert(0, str(ENGINE / "scripts"))

import torch
from eval_audio import build_model, load_cfg


def stats(t, name, ref):
    t = t.float()
    print(json.dumps({"name": name,
                      "std": round(float(t.std()), 4),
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

    ck = torch.load(ENGINE / "runs/pitchdit_b2/latest.pt", map_location="cpu", weights_only=False)
    ema = ck.get("ema", {})
    print(json.dumps({"ema_keys": len(ema), "model_keys": len(ck["model"]),
                      "ema_sample": list(ema.keys())[:3]}))

    model, cfg = build_model(cfgp, str(ENGINE / "runs/pitchdit_b2/latest.pt"), dev)
    try:
        model.load_state_dict(ema, strict=True)
        print("EMA_LOAD_OK")
        ema_ok = True
    except Exception as e:
        print("EMA_LOAD_FAIL", str(e)[:200]); ema_ok = False
    if ema_ok:
        out = model.sample(flat[None], pack[None], mask[None], seed=0)[0]
        stats(out, "ema/sample", ori)

    # 条件依赖: flat vs zero
    o_flat = model.sample(flat[None], pack[None], mask[None], seed=0)[0]
    o_zero = model.sample(torch.zeros_like(flat)[None], torch.zeros_like(pack)[None],
                          mask[None], seed=0)[0]
    print(json.dumps({"cond_dep_mse": round(float(((o_flat - o_zero) ** 2).mean()), 5),
                      "out_std": round(float(o_flat.std()), 4)}))

    # 1-step flow: t=0.5 x0 = xt - 0.5*v
    noise = torch.randn_like(ori[None])
    xt = 0.5 * noise + 0.5 * ori[None]
    t = torch.full((1,), 0.5, device=dev)
    with torch.no_grad():
        v = model(xt, t, flat[None], pack[None], mask[None])
    stats(xt[0] - 0.5 * v[0], "fracmap_x0_t0.5", ori)
    print(json.dumps({"v_std": round(float(v.std()), 4),
                      "v_target_std": round(float((noise - ori[None]).std()), 4)}))


if __name__ == "__main__":
    main()
