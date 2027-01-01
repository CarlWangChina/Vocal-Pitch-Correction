#!/usr/bin/env python3
"""生成 web/demo 下的 11 首示例音频(m4a)与 peaks.json。

每首三路: <stem>.m4a(跑调输入=target_input), <stem>_ref.m4a(参考),
r_<stem>.m4a(修音输出, 无门控 = workdir 根的 <stem>_samoye_refined.wav)。
"""
from __future__ import annotations

import os
import json
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/pitchfix_service")
V2 = Path(str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/weight_init/manual_test/v2_rerun")
WEB_DEMO = ROOT / "web" / "demo"

GROUPS = {
    "节奏偏差音准正确": ["446255_261026114052019322",
                         "686815_261026114721010677"],
    "节奏和音准都偏差": ["445425_261026120747018300",
                         "457790_261026120811012766",
                         "463294_261026120417008819"],
    "节奏正确音准偏差": ["446351_261026111827021179",
                         "464315_261026114102012522"],
    "时间差很大(test)": ["20261024_211521", "20261024_211606",
                         "20261024_211650", "20261024_211734"],
}
N_PEAKS = 1000


def to_m4a(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
                    "-c:a", "aac", "-b:a", "160k", str(dst)], check=True)


def peaks_of(wav_path: Path):
    y, _ = sf.read(wav_path)
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = np.abs(y.astype(np.float32))
    n = len(y)
    k = max(1, n // N_PEAKS)
    m = n // k
    p = y[:m * k].reshape(m, k).max(axis=1)
    mx = p.max()
    if mx <= 0:
        return None
    p = np.power(p / mx, 0.65)
    # 重采样到恰好 N_PEAKS 桶
    idx = (np.arange(N_PEAKS) * m / N_PEAKS).astype(int).clip(0, m - 1)
    return [round(float(v), 4) for v in p[idx]]


def main():
    WEB_DEMO.mkdir(parents=True, exist_ok=True)
    peaks = {}
    jobs = []
    for g, stems in GROUPS.items():
        for s in stems:
            w = V2 / s
            jobs.append((s, w / "target_input.wav", f"{s}"))
            jobs.append((s, w / "reference_input.wav", f"{s}_ref"))
            jobs.append((s, w / f"{s}_samoye_refined.wav", f"r_{s}"))
    for s, src, key in jobs:
        if not src.exists():
            print(f"SKIP {key}: {src} 不存在")
            continue
        dst = WEB_DEMO / f"{key}.m4a"
        to_m4a(src, dst)
        pk = peaks_of(src)
        if pk:
            peaks[key] = pk
        print(f"OK {key}.m4a ({dst.stat().st_size // 1024} KB)")
    (WEB_DEMO / "peaks.json").write_text(json.dumps(peaks))
    print(f"DONE demos={len(jobs)} peaks={len(peaks)}")


if __name__ == "__main__":
    main()
