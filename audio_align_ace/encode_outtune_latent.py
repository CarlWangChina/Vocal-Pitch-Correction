#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 outtune 音频(跑调干声)用 ACE-Step VAE 编成连续 latent [T,64], 存 data/cache/outtune_lat/<id>.npy。

diffusion 的条件之一 z_ot: on-manifold(真音频压的)但跑调。存连续 latent(不做 FSQ 量化),
供 diffusion 在连续空间用。断点续跑: 已存在的 npy 跳过。

用法(多进程, GPU 密集, 每进程一卡):
    CUDA_VISIBLE_DEVICES=$i python encode_outtune_latent.py --gpu 0 --shard $i --num-shards $N [--limit N]
"""
import os
import sys

_THREADS = os.environ.get("ALIGN_NUM_THREADS", "4")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, _THREADS)

import argparse  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/script/data_preprocess/audio_align")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from preprocess_align import load_id_list  # noqa: E402
from vae_fsq import decode_audio_stereo, encode_chunked, load_vae  # noqa: E402

DEFAULT_ROOT = Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))


def read_meta(z) -> dict:
    m = z["meta"]
    s = m.item() if getattr(m, "ndim", 1) == 0 else str(m)
    return json.loads(s)


def main():
    p = argparse.ArgumentParser(description="outtune 音频 -> VAE 连续 latent")
    p.add_argument("--root", default=str(DEFAULT_ROOT))
    p.add_argument("--cache-dir", default=None, help="默认 <root>/data/cache")
    p.add_argument("--out-dir", default=None, help="默认 <cache>/outtune_lat")
    p.add_argument("--id-list", default=None, help="默认 <cache>/ids_complete.txt")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--limit", type=int, default=0, help="只编前 N 首(0=全部)")
    p.add_argument("--ffmpeg", default="ffmpeg")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    log = logging.getLogger("encode_outtune_latent")

    root = Path(args.root)
    cache = Path(args.cache_dir) if args.cache_dir else root / "data" / "cache"
    out_dir = Path(args.out_dir) if args.out_dir else cache / "outtune_lat"
    out_dir.mkdir(parents=True, exist_ok=True)
    id_list_path = Path(args.id_list) if args.id_list else cache / "ids_complete.txt"
    ids = load_id_list(id_list_path)

    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16
    device = f"cuda:{args.gpu}"
    log.info("加载 VAE(%s, %s)...", device, args.dtype)
    vae = load_vae(device=device, dtype=args.dtype)

    if args.num_shards > 1:
        ids = ids[args.shard::args.num_shards]
    if args.limit:
        ids = ids[:args.limit]
    log.info("shard %d/%d: %d ids", args.shard, args.num_shards, len(ids))

    done = skipped = failed = 0
    t0 = time.time()
    for k, sid in enumerate(ids):
        out_path = out_dir / f"{sid}.npy"
        if out_path.exists():
            skipped += 1
            continue
        npz_path = cache / "outtune" / f"{sid}.npz"
        if not npz_path.exists():
            skipped += 1
            continue
        try:
            with np.load(npz_path, allow_pickle=False) as z:
                src = read_meta(z)["src"]
            wav = decode_audio_stereo(src, ffmpeg=args.ffmpeg)
            lat = encode_chunked(wav, vae, dtype)            # [T,64] on GPU
            np.save(out_path, lat.cpu().numpy().astype(np.float32))
            done += 1
        except Exception:  # noqa: BLE001
            failed += 1
            log.warning("%s 失败:\n%s", sid, traceback.format_exc())

        if (k + 1) % 20 == 0 or k + 1 == len(ids):
            el = time.time() - t0
            rate = (k + 1) / el if el else 0
            eta = (len(ids) - k - 1) / rate if rate else 0
            log.info("[%d/%d] 编 outtune latent %d 跳过 %d 失败 %d | %.1f min ETA %.1f min",
                     k + 1, len(ids), done, skipped, failed, el / 60, eta / 60)

    log.info("结束: 编 %d, 跳过 %d, 失败 %d", done, skipped, failed)


if __name__ == "__main__":
    main()
