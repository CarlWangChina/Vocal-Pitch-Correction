#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从 checkpoint 重跑测试集推理(不依赖训练进程)。

用于修好 train.py `infer_test_samples` 里 `len(rvq_codes)=Q=16` 的 bug 后, 从任意
已存 checkpoint 重新出全长度(750 帧=30s)的测试输出。跑在空闲物理 GPU 0。

用法(acestep env):
    python infer_ckpt.py --ckpt <ckpt.pt> --out <out_dir> --gpu 0
"""
import argparse
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))             # rvq 目录(model.py / train.py)

from model import RvqAlignConfig, RvqAlignModel  # noqa: E402
from train import infer_test_samples  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--out", required=True)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--max-frames", type=int, default=750)
    args = p.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    mc = cfg["model"]
    model_cfg = RvqAlignConfig(
        d_model=mc["d_model"], n_head=mc["n_head"],
        n_enc_layers=mc["n_enc_layers"], n_dec_layers=mc["n_dec_layers"],
        d_ff=mc["d_ff"], dropout=mc["dropout"],
        ppg_dim=mc["ppg_dim"], vec_dim=mc["vec_dim"], mel_dim=mc["mel_dim"],
        latent_dim=mc["latent_dim"],
        num_quantizers=mc["num_quantizers"], codebook_size=mc["codebook_size"],
        f0_bins=mc["f0_bins"],
        rope_base=mc["rope_base"], max_seq_len=mc["max_seq_len"],
        rvq_codebook_path=mc["rvq_codebook_path"],
    )
    device = f"cuda:{args.gpu}"
    model = RvqAlignModel(model_cfg).to(device)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"已加载 {args.ckpt} (step {ck.get('step')}, epoch {ck.get('epoch')})")
    infer_test_samples(model, Path(cfg["cache_dir"]), args.out, device,
                       max_frames=args.max_frames)


if __name__ == "__main__":
    main()
