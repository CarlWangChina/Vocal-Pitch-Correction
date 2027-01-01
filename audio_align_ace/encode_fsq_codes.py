#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 ori 的 48kHz 音频用 ACE-Step VAE 编成 FSQ 码, 存进 ori 缓存(复用现有 keys)。

分两阶段:
  1) 算全局 scale: python encode_fsq_codes.py --compute-scale --scale-limit 200
     对前 N 首跑 VAE encode, 逐维 abs-max 存 fsq_scale.npy。
  2) 全量编码:    python encode_fsq_codes.py --shard $i --num-shards $N
     逐首 VAE encode -> FSQ -> 追加 "fsq_codes" [T,64] uint8 到 ori npz。

断点续跑: npz 里已有 "fsq_codes" 就跳过。

用法(多进程, GPU 密集, 每进程一卡):
    CUDA_VISIBLE_DEVICES=$i python encode_fsq_codes.py --gpu 0 --shard $i --num-shards $N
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

from preprocess_align import load_id_list, save_npz  # noqa: E402
from vae_fsq import (  # noqa: E402
    SR, compute_scale, decode_audio_stereo, encode_chunked, fsq_encode, load_scale, load_vae,
)

DEFAULT_ROOT = Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))
DEFAULT_LEVELS = 17


def read_meta(z) -> dict:
    m = z["meta"]
    s = m.item() if getattr(m, "ndim", 1) == 0 else str(m)
    return json.loads(s)


def compute_and_save_scale(ids, cache, vae, dtype, levels, out_path, limit, ffmpeg, log):
    """对前 limit 首跑 VAE encode, 逐维 abs-max 累加, 存 fsq_scale.npy。"""
    ids = ids[:limit] if limit else ids
    running = torch.zeros(64)
    done = failed = 0
    t0 = time.time()
    for k, sid in enumerate(ids):
        npz_path = cache / "ori" / f"{sid}.npz"
        if not npz_path.exists():
            failed += 1
            continue
        try:
            with np.load(npz_path, allow_pickle=False) as z:
                src = read_meta(z)["src"]
            wav = decode_audio_stereo(src, ffmpeg=ffmpeg)
            lat = encode_chunked(wav, vae, dtype)  # [T,64]
            lat_max = lat.float().abs().amax(dim=0).cpu()  # [64] on CPU
            running = torch.maximum(running, lat_max)
            done += 1
        except Exception:  # noqa: BLE001
            failed += 1
            log.warning("scale 采样 %s 失败:\n%s", sid, traceback.format_exc())
        if (k + 1) % 20 == 0 or k + 1 == len(ids):
            log.info("[scale %d/%d] 完成 %d 失败 %d 用时 %.1fs",
                     k + 1, len(ids), done, failed, time.time() - t0)
    scale = running.clamp(min=1e-6)
    np.save(out_path, scale.numpy())
    log.info("全局 scale 已存 %s: %d 首, 范围 [%.3f, %.3f]",
             out_path, done, float(scale.min()), float(scale.max()))


def main():
    p = argparse.ArgumentParser(description="ori 音频 -> VAE FSQ 码")
    p.add_argument("--root", default=str(DEFAULT_ROOT))
    p.add_argument("--cache-dir", default=None, help="默认 <root>/data/cache")
    p.add_argument("--id-list", default=None, help="默认 <cache>/ids_complete.txt")
    p.add_argument("--scale-path", default=None, help="默认 <model_dir>/fsq_scale.npy")
    p.add_argument("--levels", type=int, default=DEFAULT_LEVELS, help="FSQ 级数(奇数)")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    p.add_argument("--compute-scale", action="store_true", help="只算全局 scale 就退出")
    p.add_argument("--scale-limit", type=int, default=200, help="算 scale 采样的歌曲数, 0=全部")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--ffmpeg", default="ffmpeg")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    log = logging.getLogger("encode_fsq_codes")

    root = Path(args.root)
    cache = Path(args.cache_dir) if args.cache_dir else root / "data" / "cache"
    id_list_path = Path(args.id_list) if args.id_list else cache / "ids_complete.txt"
    scale_path = Path(args.scale_path) if args.scale_path else Path(__file__).resolve().parent / "fsq_scale.npy"
    ids = load_id_list(id_list_path)

    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16
    device = f"cuda:{args.gpu}"
    log.info("加载 VAE(%s, %s)...", device, args.dtype)
    vae = load_vae(device=device, dtype=args.dtype)

    if args.compute_scale:
        log.info("算全局 scale: 采样 %d 首, levels=%d", args.scale_limit, args.levels)
        compute_and_save_scale(ids, cache, vae, dtype, args.levels, scale_path,
                               args.scale_limit, args.ffmpeg, log)
        return

    scale = load_scale(scale_path)
    log.info("加载全局 scale: %s (范围 [%.3f, %.3f])",
             scale_path, float(scale.min()), float(scale.max()))

    if args.num_shards > 1:
        ids = ids[args.shard::args.num_shards]
    log.info("shard %d/%d: %d ids, levels=%d", args.shard, args.num_shards, len(ids), args.levels)

    done = skipped = failed = 0
    t0 = time.time()
    for k, sid in enumerate(ids):
        npz_path = cache / "ori" / f"{sid}.npz"
        if not npz_path.exists():
            skipped += 1
            continue
        try:
            with np.load(npz_path, allow_pickle=False) as z:
                if "fsq_codes" in z.files:
                    skipped += 1
                    continue
                meta = read_meta(z)
                arrays = {key: z[key] for key in z.files if key != "meta"}
                src = meta["src"]
                n_f0 = len(z["f0"]) if "f0" in z.files else None
            if args.dry_run:
                done += 1
                continue
            wav = decode_audio_stereo(src, ffmpeg=args.ffmpeg)
            lat = encode_chunked(wav, vae, dtype)            # [T,64] on GPU
            codes = fsq_encode(lat, scale, args.levels)      # [T,64] uint8 on GPU
            arrays["fsq_codes"] = codes.cpu().numpy()
            meta.update(fsq_levels=args.levels, n_fsq_codes=int(codes.shape[0]))
            save_npz(npz_path, arrays, meta)

            # 帧数核对: f0@100Hz -> fsq@25Hz 应为 1/4
            if n_f0 is not None:
                expect = n_f0 / 4.0
                drift = codes.shape[0] - expect
                if abs(drift) > 2:
                    log.warning("%s 帧数可疑: fsq=%d, f0/4=%.1f (差 %.1f 帧)",
                                sid, codes.shape[0], expect, drift)
            done += 1
        except Exception:  # noqa: BLE001
            failed += 1
            log.warning("%s 失败:\n%s", sid, traceback.format_exc())

        if (k + 1) % 20 == 0 or k + 1 == len(ids):
            el = time.time() - t0
            rate = (k + 1) / el if el else 0
            eta = (len(ids) - k - 1) / rate if rate else 0
            log.info("[%d/%d ids] 编 fsq %d 跳过 %d 失败 %d | 用时 %.1f min ETA %.1f min",
                     k + 1, len(ids), done, skipped, failed, el / 60, eta / 60)

    log.info("结束: 编 fsq %d, 跳过 %d, 失败 %d", done, skipped, failed)


if __name__ == "__main__":
    main()
