#!/usr/bin/env python3
"""Create a deterministic, short-clip pitch-correction training subset."""
import os
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "")
    p.add_argument("--out", default=str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/weight_init/pitchfix_data")
    p.add_argument("--count", type=int, default=4096)
    p.add_argument("--seed", type=int, default=20261105)
    p.add_argument("--max-seconds", type=float, default=12.0)
    args = p.parse_args()

    root = Path(args.root)
    source_cache = root / "data/cache"
    raw_ts = root / "data/audio_timeshift_ext"
    ids = [x.strip() for x in open(source_cache / "ids.txt", encoding="utf-8")
           if x.strip() and not x.startswith("#")]
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(ids))

    selected = []
    durations = []
    for pos in order:
        sid = ids[int(pos)]
        if not (raw_ts / f"{sid}.m4a").is_file():
            continue
        ot_path = source_cache / "outtune" / f"{sid}.npz"
        ori_path = source_cache / "ori" / f"{sid}.npz"
        if not ot_path.is_file() or not ori_path.is_file():
            continue
        with np.load(ot_path, allow_pickle=False) as z:
            if not {"ppg", "vec", "f0", "pd", "mel", "rvq_codes"}.issubset(z.files):
                continue
            meta = json.loads(str(z["meta"]))
            duration = float(meta["duration_s"])
        with np.load(ori_path, allow_pickle=False) as z:
            if not {"f0", "pd", "rvq_codes"}.issubset(z.files):
                continue
        if duration > args.max_seconds:
            continue
        selected.append(sid)
        durations.append(duration)
        if len(selected) >= args.count:
            break

    if len(selected) != args.count:
        raise RuntimeError(f"only found {len(selected)} usable ids, requested {args.count}")
    out = Path(args.out)
    cache = out / "cache"
    (cache / "timeshift").mkdir(parents=True, exist_ok=True)
    for route in ("ori", "outtune"):
        link = cache / route
        if not link.exists():
            link.symlink_to(source_cache / route, target_is_directory=True)
    (out / "ids.txt").write_text("\n".join(selected) + "\n", encoding="utf-8")
    (out / "ids_smoke.txt").write_text(selected[0] + "\n", encoding="utf-8")
    summary = {
        "count": len(selected),
        "seed": args.seed,
        "max_seconds": args.max_seconds,
        "duration_min": float(np.min(durations)),
        "duration_median": float(np.median(durations)),
        "duration_max": float(np.max(durations)),
        "timeshift_source": str(raw_ts),
        "first_id": selected[0],
    }
    (out / "subset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
