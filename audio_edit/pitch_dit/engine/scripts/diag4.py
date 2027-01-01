#!/usr/bin/env python3
"""诊断4: 单模型、少显存的采样对照（避免 OOM）。
只跑 4 个小实验，每个 sample 后 del + empty_cache。
"""
from __future__ import annotations
import sys, json, gc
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

    model, _ = build_model(cfgp, str(ENGINE / "runs/pitchdit_b2/best.pt"), dev)
    report("std8", model.sample(flat[None], pack[None], mask[None], seed=0)[0], ori, flat)
    torch.cuda.empty_cache()

    # seeds 1,2
    for s in [1, 2]:
        report(f"std8_seed{s}", model.sample(flat[None], pack[None], mask[None], seed=s)[0], ori, flat)
        torch.cuda.empty_cache()

    # turbo8 起点扫: 不跑整条链, 只看 t=1 处 v 的尺度是否离谱
    print(json.dumps({"flat_std": round(float(flat.std()), 4),
                      "ori_std": round(float(ori.std()), 4)}))


if __name__ == "__main__":
    main()
