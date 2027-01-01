#!/usr/bin/env python3
"""Run all test_2 pairs through prepare_toolcall_pair.py in parallel."""
from __future__ import annotations

import os
import argparse
import json
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

AUDIO_EDIT = "/home/xiaoyu/anaconda3/envs/diffpitcher/bin/python"
WEIGHT = Path(str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/weight_init")
DATA = WEIGHT / "manual_test/test_2"
TS_SUFFIX = re.compile(r"_\d{18}$")


def find_pairs(root: Path):
    pairs = []
    for cat in sorted(p for p in root.iterdir() if p.is_dir()):
        for ref in sorted(cat.glob("*.m4a")):
            if TS_SUFFIX.search(ref.stem):
                continue  # 带 18 位时间戳的是被修音目标, 不是参考
            matches = sorted(
                f for f in cat.glob(f"{ref.stem}_*.m4a")
                if TS_SUFFIX.search(f.stem))
            if len(matches) != 1:
                print(f"WARN: {cat.name}/{ref.stem} 匹配到 {len(matches)} 个目标, 跳过")
                continue
            pairs.append((cat.name, ref, matches[0]))
    return pairs


def run_one(cat, ref, target, work_dir: Path, gpu: int, max_seconds: float):
    work_dir.mkdir(parents=True, exist_ok=True)
    log_path = work_dir / "prepare.log"
    cmd = [AUDIO_EDIT, "-u", str(WEIGHT / "prepare_toolcall_pair.py"),
           "--target", str(target), "--reference", str(ref),
           "--work-dir", str(work_dir), "--gpu", str(gpu)]
    if max_seconds > 0:
        cmd += ["--max-seconds", str(max_seconds)]
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as logf:
        proc = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT)
    ok = (proc.returncode == 0
          and (work_dir / "metrics.json").is_file()
          and (work_dir / f"{target.stem}_corrected.wav").is_file())
    return {
        "category": cat, "reference": str(ref), "target": str(target),
        "work_dir": str(work_dir), "gpu": gpu, "returncode": proc.returncode,
        "seconds_wall": round(time.time() - t0, 1), "ok": ok,
        "log": str(log_path),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default=str(DATA))
    p.add_argument("--out-root", default=str(WEIGHT / "manual_test/test_2_outputs"))
    p.add_argument("--gpus", default="2,3,4,5,6,7")
    p.add_argument("--max-seconds", type=float, default=0.0)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()

    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    pairs = find_pairs(Path(args.data_root))
    print(f"共 {len(pairs)} 对, GPU={gpus}, max_seconds={args.max_seconds}")
    if not pairs:
        return

    results = []
    with ThreadPoolExecutor(max_workers=min(args.workers, len(gpus))) as ex:
        futures = {}
        for i, (cat, ref, target) in enumerate(pairs):
            work_dir = Path(args.out_root) / cat / target.stem
            futures[ex.submit(run_one, cat, ref, target, work_dir,
                              gpus[i % len(gpus)], args.max_seconds)] = target.stem
        for fut in as_completed(futures):
            r = fut.result()
            results.append(r)
            print(json.dumps({k: r[k] for k in ("target", "gpu", "ok",
                                                "seconds_wall")},
                             ensure_ascii=False))

    summary_path = Path(args.out_root) / "run_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps({"total": len(results),
                    "ok": sum(1 for r in results if r["ok"]),
                    "results": sorted(results, key=lambda r: r["target"])},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"summary: {summary_path}  ok={sum(1 for r in results if r['ok'])}/{len(results)}")


if __name__ == "__main__":
    main()
