#!/usr/bin/env python3
"""诊断: 条件=ori latent 时 sample 能否复现 ori（验证架构/权重是否真的在走条件）。"""
from __future__ import annotations
import sys, json
from pathlib import Path
import numpy as np

ENGINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ENGINE))
sys.path.insert(0, str(ENGINE / "scripts"))

import torch
from eval_audio import build_model, load_cfg


def run(model, flat, ori, pack, mask, dev, tag, rows):
    out = model.sample(flat[None], pack[None], mask[None], seed=0)[0]
    mse = float(((out - ori) ** 2).mean())
    base = float(((flat - ori) ** 2).mean())
    cos = float(torch.nn.functional.cosine_similarity(out.flatten(), ori.flatten(), dim=0))
    r = {"tag": tag, "mse": round(mse, 5), "base_mse": round(base, 5),
         "ratio": round(mse / max(base, 1e-12), 4), "cos": round(cos, 4)}
    rows.append(r); print(json.dumps(r), flush=True)


def main():
    sid = sys.argv[1]
    dev = "cuda:0"
    model, cfg = build_model(str(ENGINE / "configs/pitchdit_batch1.yaml"),
                             str(ENGINE / "runs/pitchdit_b2/best.pt"), dev)
    root = Path(load_cfg(str(ENGINE / "configs/pitchdit_batch1.yaml"))["data"]["root"])
    z = np.load(root / sid / "pair.npz")
    flat = torch.from_numpy(z["flat_latent"][:600]).to(dev)
    ori = torch.from_numpy(z["ori_latent"][:600]).to(dev)
    pack = torch.from_numpy(z["f0_pack"][:600]).to(dev)
    mask = torch.from_numpy(z["chunk_mask"][:600]).to(dev)
    rows = []
    run(model, flat, ori, pack, mask, dev, "cond=flat", rows)
    run(model, ori, ori, pack, mask, dev, "cond=ori", rows)
    run(model, flat, ori, torch.zeros_like(pack), mask, dev, "cond=flat,f0=0", rows)
    run(model, flat, ori, pack, torch.ones_like(mask), dev, "cond=flat,mask=1", rows)
    # 4 步 / 2 步
    for st in [2, 4]:
        out = model.sample(flat[None], pack[None], mask[None], seed=0, steps=st)[0]
        print(json.dumps({"tag": f"steps={st}", "mse": round(float(((out-ori)**2).mean()),5)}))


if __name__ == "__main__":
    main()
