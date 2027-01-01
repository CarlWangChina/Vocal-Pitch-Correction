#!/usr/bin/env python3
"""Reconstruct the exact untrained initial weights of the pitchfix run.

Replay of the training start: same seed -> RvqAlignModel random init
-> warm=True prefix-copy load from warm_start_ckpt. Saved as a checkpoint
compatible with infer_generic_pair.py --ckpt, for trained-vs-untrained
comparison.
"""
from __future__ import annotations

import os
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))
WEIGHT = ROOT / "weight_init"
sys.path.insert(0, str(WEIGHT))

from model import RvqAlignModel  # noqa: E402
from train_cur import load_ckpt  # noqa: E402
from train_pitchfix import model_config  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(WEIGHT / "pitchfix_config.yaml"))
    p.add_argument("--out", default=str(
        WEIGHT / "runs/pitchfix_kp_dtw_20261105/initial_untrained.pt"))
    args = p.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    seed = int(cfg["train"]["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = RvqAlignModel(model_config(cfg["model"]))  # 随机初始化 (std=0.02)
    warm = cfg["train"].get("warm_start_ckpt")
    if warm and Path(warm).is_file():
        load_ckpt(warm, model, None, None, warm=True)
    model.eval()

    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    payload = {"model": sd, "step": 0, "epoch": 0,
               "note": "reconstructed untrained initial weights "
                       "(seed + warm-start replay), not a training checkpoint"}
    torch.save(payload, args.out)
    report = {
        "out": str(args.out), "seed": seed,
        "warm_start_ckpt": warm, "num_tensors": len(sd),
        "param_count": sum(v.numel() for v in sd.values()),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
