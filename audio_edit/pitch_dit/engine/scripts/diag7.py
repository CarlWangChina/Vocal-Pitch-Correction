#!/usr/bin/env python3
"""诊断7: EMA vs model — 只对可训参数做 EMA，关键: 用带自动混合的采样。

之前发现:
  - best.pt/model 的 8 步 turbo 采样 latent MSE 0.158 (比 flat 基线 0.257 好，但远不如
    t=0.5 单步 x0hat 的 0.079 → 说明训练只覆盖 t∈(0.2,0.8)，t=1 处速度未训练)。
  - 采样起点 t=1.0 · noise 在训练分布外 → 8 步轨迹被 t=1 的垃圾速度污染。
对策: 从 t=0.5 附近起（x_t = t·noise + (1-t)·flat，把条件当数据先验），
      t 递减 x0hat 迭代（预测 x0 再重加噪），避免积分到 t=0 的外推。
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


def main():
    sid = sys.argv[1] if len(sys.argv) > 1 else "17_69_176954"
    dev = "cuda:0"
    cfgp = str(ENGINE / "configs/pitchdit_b1_eval.yaml")
    root = Path(load_cfg(cfgp)["data"]["root"])
    z = np.load(root / sid / "pair.npz")
    W = 600
    flat = torch.from_numpy(z["flat_latent"][:W]).to(dev)
    ori = torch.from_numpy(z["ori_latent"][:W]).to(dev)
    pack = torch.from_numpy(z["f0_pack"][:W]).to(dev)
    mask = torch.from_numpy(z["chunk_mask"][:W]).to(dev)

    # 1) model 权重
    m1, _ = build_model(cfgp, str(ENGINE / "runs/pitchdit_b2/best.pt"), dev)
    with torch.no_grad():
        out = m1.sample(flat[None], pack[None], mask[None], seed=0)[0]
    report("best/model std8", out, ori, flat)
    del m1; torch.cuda.empty_cache()

    # 2) EMA 权重（只有可训参数）
    ck = torch.load(ENGINE / "runs/pitchdit_b2/latest.pt", map_location="cpu", weights_only=False)
    ema = ck["ema"]
    m2, _ = build_model(cfgp, str(ENGINE / "runs/pitchdit_b2/latest.pt"), dev)
    sd = m2.state_dict()
    miss = [k for k in ema if k not in sd]
    print(json.dumps({"ema_n": len(ema), "missing_in_model": miss[:5]}))
    for k, v in ema.items():
        sd[k] = v.to(sd[k].device, sd[k].dtype)
    m2.load_state_dict(sd, strict=True); m2.eval()
    with torch.no_grad():
        out = m2.sample(flat[None], pack[None], mask[None], seed=0)[0]
    report("latest/ema std8", out, ori, flat)
    del m2; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
