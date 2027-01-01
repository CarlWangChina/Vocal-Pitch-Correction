#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 data/cache 里的 Mimi RVQ 码从 8 层原地升级到 32 层(保留 ppg/vec/f0/pd)。

依赖性质(已实测): Mimi RVQ 逐层残差量化, 32 层码前 8 层 == 单独编码 8 层(100% 一致),
所以原地覆盖**无信息损失**; 8 层码随时可取 codes[:8]。

只重编码 codes, 不重抽 ppg/vec/f0(samoye 慢, 且与层数无关)。断点续跑靠
meta.num_quantizers 判断, 已升级的直接跳过。原子写(tmp+rename), 中断不留半成品。

用法(8 卡, 每卡一个进程):
    for i in 0 1 2 3 4 5 6 7; do
      CUDA_VISIBLE_DEVICES=$i python upgrade_codes_32.py --shard $i --num-shards 8 &
    done
先 dry-run 数一遍待升级数量:
    python upgrade_codes_32.py --dry-run
"""
import os
import sys

# 必须在 import torch 前设置(与 preprocess_align 一致)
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

torch.set_num_threads(int(_THREADS))

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mimi_codec import MimiCodec  # noqa: E402
from preprocess_align import SR24, decode_audio, load_id_list, save_npz  # noqa: E402

DEFAULT_ROOT = Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))


def read_meta(z) -> dict:
    """npz 里的 meta 是 json 字符串(0-d unicode 数组), 还原成 dict。"""
    m = z["meta"]
    s = m.item() if getattr(m, "ndim", 1) == 0 else str(m)
    return json.loads(s)


def main():
    p = argparse.ArgumentParser(description="缓存 RVQ 码 8 -> 32 层升级")
    p.add_argument("--root", default=str(DEFAULT_ROOT))
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--mimi-dir", default=None)
    p.add_argument("--id-list", default=None, help="默认 <cache>/ids_complete.txt")
    p.add_argument("--datasets", default="ori,outtune,timeshift")
    p.add_argument("--num-quantizers", type=int, default=32)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--chunk-s", type=float, default=120.0)
    p.add_argument("--warmup-s", type=float, default=24.0)
    p.add_argument("--ffmpeg", default="ffmpeg")
    p.add_argument("--dry-run", action="store_true", help="只统计待升级数量, 不写")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    log = logging.getLogger("upgrade32")
    for noisy in ("numba", "numba.core", "librosa", "matplotlib", "urllib3", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    root = Path(args.root)
    cache = Path(args.cache_dir) if args.cache_dir else root / "data" / "cache"
    mimi_dir = Path(args.mimi_dir) if args.mimi_dir else root / "models" / "mimi"
    id_list_path = Path(args.id_list) if args.id_list else cache / "ids_complete.txt"
    ids = load_id_list(id_list_path)
    names = [x.strip() for x in args.datasets.split(",") if x.strip()]
    nq = args.num_quantizers

    log.info("加载 Mimi %d 层 codec", nq)
    codec = MimiCodec(mimi_dir, device=f"cuda:{args.gpu}", num_quantizers=nq,
                      half=False, chunk_s=args.chunk_s, warmup_s=args.warmup_s)

    if args.num_shards > 1:
        ids = ids[args.shard::args.num_shards]
    log.info("shard %d/%d: %d ids, 数据集 %s, dry-run=%s",
             args.shard, args.num_shards, len(ids), names, args.dry_run)

    done = skipped = failed = 0
    t0 = time.time()
    for k, sid in enumerate(ids):
        for n in names:
            npz_path = cache / n / f"{sid}.npz"
            if not npz_path.exists():
                skipped += 1
                continue
            try:
                with np.load(npz_path, allow_pickle=False) as z:
                    meta = read_meta(z)
                    if meta.get("num_quantizers") == nq:
                        skipped += 1
                        continue
                    # 保留 codes 之外的 ppg/vec/f0/pd
                    arrays = {key: z[key] for key in z.files if key not in ("meta", "codes")}
                    src = meta["src"]
                if not os.path.exists(src):
                    failed += 1
                    log.warning("%s/%s 源音频缺失: %s", n, sid, src)
                    continue
                if args.dry_run:
                    done += 1
                    continue
                wav24 = decode_audio(src, SR24, args.ffmpeg)
                codes = codec.encode(wav24)                     # (nq, T)
                if codes.shape[0] != nq:
                    raise RuntimeError(f"codes 层数 {codes.shape[0]} != {nq}")
                meta["num_quantizers"] = int(codes.shape[0])
                meta["n_codes"] = int(codes.shape[1])
                arrays["codes"] = codes
                save_npz(npz_path, arrays, meta)
                done += 1
            except Exception:
                failed += 1
                log.warning("%s/%s 失败:\n%s", n, sid, traceback.format_exc())

        if (k + 1) % 20 == 0 or k + 1 == len(ids):
            el = time.time() - t0
            rate = (k + 1) / el if el else 0
            eta = (len(ids) - k - 1) / rate if rate else 0
            log.info("[%d/%d ids] 升级 %d 跳过 %d 失败 %d | 用时 %.1f min ETA %.1f min",
                     k + 1, len(ids), done, skipped, failed, el / 60, eta / 60)

    log.info("结束: 升级 %d, 跳过 %d, 失败 %d", done, skipped, failed)


if __name__ == "__main__":
    main()
