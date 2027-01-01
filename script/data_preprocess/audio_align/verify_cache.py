#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""抽查 cache 产物的完整性。

批量跑完后过一遍, 确认没有半截文件、帧数没错位、码值在码本范围内。
默认随机抽 200 个 id, `--all` 查全部(4586 个大约要几分钟, 因为要真读 npz)。

    python verify_cache.py                    # 抽查 200 个
    python verify_cache.py --datasets ori     # 只查某个数据集
    python verify_cache.py --all
"""

import os
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from frame_rate import CODEC_RATE, F0_RATE, FEAT_RATE  # noqa: E402

CODEBOOK_SIZE = 2048


def check_one(path):
    """返回问题列表, 空列表表示没问题。"""
    problems = []
    try:
        d = np.load(path)
    except Exception as e:
        return [f"读取失败: {type(e).__name__}: {e}"]

    if "meta" not in d.files:
        return ["缺少 meta"]
    meta = json.loads(str(d["meta"]))
    grid = meta.get("grid")

    if "codes" not in d.files:
        problems.append("缺少 codes")
        return problems

    codes = d["codes"]
    if codes.ndim != 2:
        problems.append(f"codes 维度不对: {codes.shape}")
        return problems
    n_codes = codes.shape[1]
    if codes.min() < 0 or codes.max() >= CODEBOOK_SIZE:
        problems.append(f"码值越界: [{codes.min()}, {codes.max()}]")
    if n_codes != meta.get("n_codes"):
        problems.append(f"codes 帧数 {n_codes} 与 meta 的 {meta.get('n_codes')} 不符")

    # 各路特征换算成秒后应该一致
    spans = {"codes": n_codes / CODEC_RATE}
    if "ppg" in d.files:
        rate = CODEC_RATE if grid == "codec" else FEAT_RATE
        spans["ppg"] = d["ppg"].shape[0] / rate
        spans["vec"] = d["vec"].shape[0] / rate
    if "f0" in d.files:
        rate = CODEC_RATE if grid == "codec" else F0_RATE
        spans["f0"] = d["f0"].shape[0] / rate
        spans["pd"] = d["pd"].shape[0] / rate
    if max(spans.values()) - min(spans.values()) > 0.5:
        problems.append("帧数不一致: " + " ".join(f"{k}={v:.2f}s" for k, v in spans.items()))

    if grid == "codec":
        for k in ("ppg", "vec", "f0", "pd"):
            if k in d.files and d[k].shape[0] != n_codes:
                problems.append(f"grid=codec 但 {k} 帧数 {d[k].shape[0]} != codes {n_codes}")

    if "ppg" in d.files and not np.isfinite(d["ppg"].astype(np.float32)).all():
        problems.append("ppg 含 NaN/Inf")
    if "f0" in d.files and not np.isfinite(d["f0"]).all():
        problems.append("f0 含 NaN/Inf")
    return problems


def main():
    p = argparse.ArgumentParser(description="抽查 audio_align cache 产物")
    p.add_argument("--cache-dir", default=str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/data/cache")
    p.add_argument("--datasets", default="timeshift,outtune,ori")
    p.add_argument("--sample", type=int, default=200, help="每个数据集抽查数量")
    p.add_argument("--all", action="store_true", help="查全部")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    cache = Path(args.cache_dir)
    rng = random.Random(args.seed)
    total_bad = 0

    for ds in [x.strip() for x in args.datasets.split(",") if x.strip()]:
        d = cache / ds
        if not d.is_dir():
            print(f"{ds:10s} 目录不存在, 跳过")
            continue
        files = sorted(d.glob("*.npz"))
        picked = files if args.all else rng.sample(files, min(args.sample, len(files)))
        bad = 0
        for f in picked:
            probs = check_one(f)
            if probs:
                bad += 1
                print(f"  [{ds}/{f.stem}] " + "; ".join(probs))
        total_bad += bad
        size = sum(f.stat().st_size for f in files) / 1e9
        print(f"{ds:10s} 共 {len(files)} 个 / {size:.1f} GB, 抽查 {len(picked)} 个, 有问题 {bad} 个")

    print("全部通过" if total_bad == 0 else f"共 {total_bad} 个文件有问题")
    return 1 if total_bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
