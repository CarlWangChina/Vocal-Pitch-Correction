#!/usr/bin/env python3
"""采样式/步数对照: latent 空间 MSE vs ori（不跑 VAE，快）。
用法: bench_sampler.py <sid> [<sid2> ...]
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

def main():
    ss = sys.argv[1:]
    dev = "cuda:0"
    model, cfg = build_model(str(ENGINE / "configs/pitchdit_batch1.yaml"),
                             str(ENGINE / "runs/pitchdit_b2/best.pt"), dev)
    root = Path(load_cfg(str(ENGINE / "configs/pitchdit_batch1.yaml"))["data"]["root"])

    scheds = {
        "turbo8": [1.0,0.9545454545454546,0.9,0.8333333333333334,0.75,0.6428571428571429,0.5,0.3],
        "uniform8": list(np.linspace(1.0, 0.0, 9))[:-1],
        "uniform20": list(np.linspace(1.0, 0.0, 21))[:-1],
        "uniform50": list(np.linspace(1.0, 0.0, 51))[:-1],
    }
    rows = []
    for sid in ss:
        z = np.load(root / sid / "pair.npz")
        flat = torch.from_numpy(z["flat_latent"][:600]).to(dev)
        ori = torch.from_numpy(z["ori_latent"][:600]).to(dev)
        pack = torch.from_numpy(z["f0_pack"][:600]).to(dev)
        mask = torch.from_numpy(z["chunk_mask"][:600]).to(dev)
        for name, sched in scheds.items():
            out = model.sample(flat[None], pack[None], mask[None], t_schedule=sched, seed=0)[0]
            mse = float(((out - ori) ** 2).mean())
            base = float(((flat - ori) ** 2).mean())
            cos = float(torch.nn.functional.cosine_similarity(out.flatten(), ori.flatten(), dim=0))
            rows.append({"sid": sid, "sched": name, "mse": round(mse, 5),
                         "base_flat_mse": round(base, 5), "ratio": round(mse / base, 4),
                         "cos": round(cos, 4)})
            print(json.dumps(rows[-1]), flush=True)
    rms = np.mean([r["mse"] for r in rows if r["sched"] == "turbo8"])
    print("MEAN turbo8 mse", round(float(rms), 5))

if __name__ == "__main__":
    main()
