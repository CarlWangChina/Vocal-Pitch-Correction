#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用 transformer(纯 CE 基线)生成 z_hat = 预测 latent 的连续去量化向量 [T,64]。

diffusion 的条件之一 z_hat: 音准/对齐对, 但 off-manifold。取每首前 max_frames(默认 750=30s)
帧——与 transformer 训练 chunk 一致, 超出会退化(见 memory audio-align-longgen-noise)。

存 data/cache/zhat/<id>.npy。断点续跑: 已存在跳过。
用法:
    python gen_transformer_zhat.py --ckpt <step2000.pt> --gpu 0 --limit N
"""
import os
import sys

_THREADS = os.environ.get("ALIGN_NUM_THREADS", "4")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, _THREADS)

import argparse  # noqa: E402
import logging  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/script/data_preprocess/audio_align")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from preprocess_align import load_id_list  # noqa: E402
from model import FsqAlignConfig, FsqAlignModel  # noqa: E402
from dataset import build_feature, load_npz  # noqa: E402

DEFAULT_ROOT = Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))
DEFAULT_CKPT = DEFAULT_ROOT / "models" / "audio_align_ace_gan" / "ckpts" / "step2000.pt"


def main():
    p = argparse.ArgumentParser(description="transformer -> z_hat 连续 latent")
    p.add_argument("--root", default=str(DEFAULT_ROOT))
    p.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    p.add_argument("--cache-dir", default=None, help="默认 <root>/data/cache")
    p.add_argument("--out-dir", default=None, help="默认 <cache>/zhat")
    p.add_argument("--id-list", default=None, help="默认 <cache>/ids_complete.txt")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--max-frames", type=int, default=750, help="每首取前 N 帧(30s=750)")
    p.add_argument("--limit", type=int, default=0, help="只处理前 N 首(0=全部)")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    log = logging.getLogger("gen_zhat")

    root = Path(args.root)
    cache = Path(args.cache_dir) if args.cache_dir else root / "data" / "cache"
    out_dir = Path(args.out_dir) if args.out_dir else cache / "zhat"
    out_dir.mkdir(parents=True, exist_ok=True)
    id_list_path = Path(args.id_list) if args.id_list else cache / "ids_complete.txt"
    ids = load_id_list(id_list_path)
    if args.limit:
        ids = ids[:args.limit]

    device = f"cuda:{args.gpu}"
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    mc = ck["config"]["model"]
    model_cfg = FsqAlignConfig(
        d_model=mc["d_model"], n_head=mc["n_head"],
        n_enc_layers=mc["n_enc_layers"], n_dec_layers=mc["n_dec_layers"],
        d_ff=mc["d_ff"], dropout=mc["dropout"],
        ppg_dim=mc["ppg_dim"], vec_dim=mc["vec_dim"],
        latent_dim=mc["latent_dim"], fsq_levels=mc["fsq_levels"],
        rope_base=mc["rope_base"], max_seq_len=mc["max_seq_len"],
        fsq_scale_path=mc["fsq_scale_path"],
    )
    model = FsqAlignModel(model_cfg).to(device).eval()
    model.load_state_dict(ck["model"])
    log.info("加载模型 %s (step %d), %d ids", args.ckpt, ck.get("step", 0), len(ids))

    done = skipped = failed = 0
    t0 = time.time()
    with torch.no_grad():
        for k, sid in enumerate(ids):
            out_path = out_dir / f"{sid}.npy"
            if out_path.exists():
                skipped += 1
                continue
            try:
                ts = load_npz(cache, "timeshift", sid)
                ot = load_npz(cache, "outtune", sid)
                ori = load_npz(cache, "ori", sid)
                if "fsq_codes" not in ori:
                    skipped += 1
                    continue
                T = min(len(ts["ppg"]) // 2, len(ot["ppg"]) // 2, len(ori["fsq_codes"]), args.max_frames)
                feat_ts = torch.from_numpy(build_feature(ts, T)).float().unsqueeze(0).to(device)
                feat_ot = torch.from_numpy(build_feature(ot, T)).float().unsqueeze(0).to(device)
                codes, latent = model.generate(feat_ts, feat_ot)   # latent [1,T,64] 已去量化
                np.save(out_path, latent[0].cpu().numpy().astype(np.float32))
                done += 1
            except Exception:  # noqa: BLE001
                failed += 1
                log.warning("%s 失败:\n%s", sid, traceback.format_exc())

            if (k + 1) % 20 == 0 or k + 1 == len(ids):
                el = time.time() - t0
                rate = (k + 1) / el if el else 0
                eta = (len(ids) - k - 1) / rate if rate else 0
                log.info("[%d/%d] 生成 z_hat %d 跳过 %d 失败 %d | %.1f min ETA %.1f min",
                         k + 1, len(ids), done, skipped, failed, el / 60, eta / 60)

    log.info("结束: 生成 %d, 跳过 %d, 失败 %d", done, skipped, failed)


if __name__ == "__main__":
    main()
