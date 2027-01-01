#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""给 ori 缓存补抽 f0 + periodicity(复用现有 codes, 不重编码)。

背景: 模型新增 f0 输出头, 训练目标 = 输出音频(ori)的 f0。ori 之前只存了 codes,
没抽 f0。这个脚本只加载 crepe, 对 ori 音频抽 f0/pd 加进现有 npz, 不碰 codes、不加载 Mimi。

用法(8 卡, 每卡一个进程):
    for i in 0 1 2 3 4 5 6 7; do
      CUDA_VISIBLE_DEVICES=$i nohup python add_ori_f0.py --shard $i --num-shards 8 > /tmp/add_ori_f0_$i.log 2>&1 &
    done
断点续跑: npz 里已有 "f0" 就跳过。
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

torch.set_num_threads(int(_THREADS))

sys.path.insert(0, str(Path(__file__).resolve().parent))

from preprocess_align import SR16, decode_audio, load_id_list, save_npz  # noqa: E402
from samoye_feats import SamoyeExtractor  # noqa: E402

DEFAULT_ROOT = Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))


def read_meta(z) -> dict:
    m = z["meta"]
    s = m.item() if getattr(m, "ndim", 1) == 0 else str(m)
    return json.loads(s)


def main():
    p = argparse.ArgumentParser(description="ori 缓存补抽 f0")
    p.add_argument("--root", default=str(DEFAULT_ROOT))
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--samoye", default=None)
    p.add_argument("--id-list", default=None, help="默认 <cache>/ids_complete.txt")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--ffmpeg", default="ffmpeg")
    p.add_argument("--dry-run", action="store_true", help="只统计待补数量, 不写")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    log = logging.getLogger("add_ori_f0")
    for noisy in ("numba", "numba.core", "librosa", "matplotlib", "urllib3", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    root = Path(args.root)
    cache = Path(args.cache_dir) if args.cache_dir else root / "data" / "cache"
    samoye = Path(args.samoye) if args.samoye else root / "samoye"
    id_list_path = Path(args.id_list) if args.id_list else cache / "ids_complete.txt"
    ids = load_id_list(id_list_path)

    log.info("加载 crepe(samoye, need=f0)")
    extractor = SamoyeExtractor(samoye, device=f"cuda:{args.gpu}", need=("f0",))

    if args.num_shards > 1:
        ids = ids[args.shard::args.num_shards]
    log.info("shard %d/%d: %d ids, dry-run=%s", args.shard, args.num_shards, len(ids), args.dry_run)

    done = skipped = failed = 0
    t0 = time.time()
    for k, sid in enumerate(ids):
        npz_path = cache / "ori" / f"{sid}.npz"
        if not npz_path.exists():
            skipped += 1
            continue
        try:
            with np.load(npz_path, allow_pickle=False) as z:
                if "f0" in z.files:
                    skipped += 1
                    continue
                meta = read_meta(z)
                arrays = {key: z[key] for key in z.files if key != "meta"}
                src = meta["src"]
            if not os.path.exists(src):
                failed += 1
                log.warning("源音频缺失 %s: %s", sid, src)
                continue
            if args.dry_run:
                done += 1
                continue
            wav16 = decode_audio(src, SR16, args.ffmpeg)
            f0, pd = extractor.f0(wav16)                 # 100Hz
            arrays["f0"] = f0.astype(np.float32)
            arrays["pd"] = pd.astype(np.float16)
            save_npz(npz_path, arrays, meta)
            done += 1
        except Exception:
            failed += 1
            log.warning("%s 失败:\n%s", sid, traceback.format_exc())

        if (k + 1) % 20 == 0 or k + 1 == len(ids):
            el = time.time() - t0
            rate = (k + 1) / el if el else 0
            eta = (len(ids) - k - 1) / rate if rate else 0
            log.info("[%d/%d ids] 加 f0 %d 跳过 %d 失败 %d | 用时 %.1f min ETA %.1f min",
                     k + 1, len(ids), done, skipped, failed, el / 60, eta / 60)

    log.info("结束: 加 f0 %d, 跳过 %d, 失败 %d", done, skipped, failed)


if __name__ == "__main__":
    main()
