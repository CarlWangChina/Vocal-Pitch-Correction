#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 ori/timeshift/outtune 的 48kHz 音频用 ACE-Step VAE + RVQ 码本编成 RVQ 码, 追加进对应 npz。

分两阶段:
  1) 训码本: python encode_rvq_codes.py --compute-codebook --sample 500
     采样前 N 首 ori -> VAE encode -> 逐层残差 k-means -> 存 rvq_codebook.npy + 报逐层 SNR。
  2) 全量编码: python encode_rvq_codes.py --shard $i --num-shards $N
     逐 id 编 ori/timeshift/outtune 三路 -> rvq_codes (Q,T) int16 -> 追加进 npz。

断点续跑: npz 已有 "rvq_codes" 就跳过。

用法(多进程, GPU 密集, 每进程一卡):
    CUDA_VISIBLE_DEVICES=$i python encode_rvq_codes.py --gpu 0 --shard $i --num-shards $N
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
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "audio_align_ace"))  # vae_fsq.py

from preprocess_align import load_id_list, save_npz  # noqa: E402
from vae_fsq import decode_audio_stereo, encode_chunked, load_vae  # noqa: E402
from rvq_codebook import collect_latents, load_codebook, rvq_encode, train_rvq  # noqa: E402

DEFAULT_ROOT = Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))
DEFAULT_Q = 16
DEFAULT_V = 2048
DATASETS = ("ori", "timeshift", "outtune", "outtune_noise", "timeshift_svc")
# 默认编码这三路(与历史行为一致); outtune_noise 必须 --datasets 显式点名。
DEFAULT_DATASETS = ("ori", "timeshift", "outtune")


def read_meta(z) -> dict:
    m = z["meta"]
    s = m.item() if getattr(m, "ndim", 1) == 0 else str(m)
    return json.loads(s)


def compute_and_save_codebook(ids, cache, sample, Q, V, iters, batch_size,
                              out_path, device, dtype, ffmpeg, log):
    lat, done, failed = collect_latents(ids, cache, sample, device, dtype, ffmpeg, log)
    log.info("开始训练 RVQ 码本: Q=%d V=%d iters=%d 帧=%d (%.1fM)",
             Q, V, iters, lat.shape[0], lat.shape[0] / 1e6)
    t0 = time.time()
    cb, snrs = train_rvq(lat, Q, V, iters=iters, batch_size=batch_size, device=device)
    np.save(out_path, cb.cpu().numpy().astype(np.float32))
    log.info("码本已存 %s: shape %s, 用时 %.1f min", out_path, tuple(cb.shape), (time.time() - t0) / 60)
    for q, s in enumerate(snrs):
        log.info("  层 %2d 累计重构 SNR %7.2f dB", q + 1, s)


def main():
    p = argparse.ArgumentParser(description="音频 -> VAE latent -> RVQ 码")
    p.add_argument("--root", default=str(DEFAULT_ROOT))
    p.add_argument("--cache-dir", default=None, help="默认 <root>/data/cache")
    p.add_argument("--id-list", default=None, help="默认 <cache>/ids_complete.txt")
    p.add_argument("--codebook-path", default=None, help="默认 <model_dir>/rvq_codebook.npy")
    p.add_argument("--num-quantizers", type=int, default=DEFAULT_Q, help="RVQ 层数 Q")
    p.add_argument("--codebook-size", type=int, default=DEFAULT_V, help="每层码字数 V")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    p.add_argument("--compute-codebook", action="store_true", help="只训码本就退出")
    p.add_argument("--sample", type=int, default=500, help="训码本采样的歌曲数, 0=全部")
    p.add_argument("--iters", type=int, default=20, help="每层 k-means 迭代次数")
    p.add_argument("--batch-size", type=int, default=4096, help="k-means 每批帧数(控显存)")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--datasets", default=None,
                   help="要编码的数据集, 逗号分隔, 默认全部 ori,timeshift,outtune;"
                        " 抗噪续训用 outtune_noise,timeshift,ori")
    p.add_argument("--ffmpeg", default="ffmpeg")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    log = logging.getLogger("encode_rvq_codes")

    root = Path(args.root)
    cache = Path(args.cache_dir) if args.cache_dir else root / "data" / "cache"
    id_list_path = Path(args.id_list) if args.id_list else cache / "ids_complete.txt"
    codebook_path = (Path(args.codebook_path) if args.codebook_path
                     else Path(__file__).resolve().parent / "rvq_codebook.npy")
    ids = load_id_list(id_list_path)

    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16
    device = f"cuda:{args.gpu}"

    if args.compute_codebook:
        log.info("训码本: 采样 %d 首, Q=%d V=%d iters=%d", args.sample, args.num_quantizers,
                 args.codebook_size, args.iters)
        compute_and_save_codebook(ids, cache, args.sample, args.num_quantizers,
                                  args.codebook_size, args.iters, args.batch_size,
                                  codebook_path, device, dtype, args.ffmpeg, log)
        return

    log.info("加载码本: %s", codebook_path)
    codebook = load_codebook(str(codebook_path), device=device)
    log.info("加载 VAE(%s)...", device)
    vae = load_vae(device=device, dtype=args.dtype)

    # 训练可用的三路: ori(目标) / timeshift(ts 槽) / outtune(ot 槽) 以及抗噪版 outtune_noise
    if args.datasets:
        datasets = tuple(x.strip() for x in args.datasets.split(",") if x.strip())
        unknown = [d for d in datasets if d not in DATASETS]
        if unknown:
            raise SystemExit(f"未知数据集: {unknown}, 可选 {DATASETS}")
    else:
        datasets = DEFAULT_DATASETS
    log.info("编码数据集: %s", ",".join(datasets))

    if args.num_shards > 1:
        ids = ids[args.shard::args.num_shards]
    log.info("shard %d/%d: %d ids, Q=%d V=%d", args.shard, args.num_shards,
             len(ids), args.num_quantizers, args.codebook_size)

    done = skipped = failed = 0
    t0 = time.time()
    for k, sid in enumerate(ids):
        try:
            for ds in datasets:
                npz_path = cache / ds / f"{sid}.npz"
                if not npz_path.exists():
                    continue
                with np.load(npz_path, allow_pickle=False) as z:
                    if "rvq_codes" in z.files:
                        continue
                    meta = read_meta(z)
                    arrays = {key: z[key] for key in z.files if key != "meta"}
                    src = meta["src"]
                    n_f0 = len(z["f0"]) if "f0" in z.files else None
                if args.dry_run:
                    continue
                wav = decode_audio_stereo(src, ffmpeg=args.ffmpeg)
                lat = encode_chunked(wav, vae, dtype)            # [T,64] on GPU
                codes = rvq_encode(lat, codebook)                # (Q,T) int16
                arrays["rvq_codes"] = codes
                meta.update(rvq_num_quantizers=args.num_quantizers,
                            rvq_codebook_size=args.codebook_size,
                            n_rvq_codes=int(codes.shape[1]))
                save_npz(npz_path, arrays, meta)

                if n_f0 is not None:
                    expect = n_f0 / 4.0
                    drift = codes.shape[1] - expect
                    if abs(drift) > 2:
                        log.warning("%s/%s 帧数可疑: rvq=%d, f0/4=%.1f (差 %.1f 帧)",
                                    ds, sid, codes.shape[1], expect, drift)
            done += 1
        except Exception:  # noqa: BLE001
            failed += 1
            log.warning("%s 失败:\n%s", sid, traceback.format_exc())

        if (k + 1) % 20 == 0 or k + 1 == len(ids):
            el = time.time() - t0
            rate = (k + 1) / el if el else 0
            eta = (len(ids) - k - 1) / rate if rate else 0
            log.info("[%d/%d ids] 完成 %d 跳过 %d 失败 %d | 用时 %.1f min ETA %.1f min",
                     k + 1, len(ids), done, skipped, failed, el / 60, eta / 60)

    log.info("结束: 完成 %d, 跳过 %d, 失败 %d", done, skipped, failed)


if __name__ == "__main__":
    main()
