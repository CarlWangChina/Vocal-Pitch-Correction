#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""phase4 开训前就绪检查: ids × 3 路 × 必需 key 全量开箱核对。

必需 key(见 dataset.py):
  ts 槽(timeshift_svc) / ot 槽(outtune) / ori: 都要 rvq_codes
  ts 槽 / ot 槽(非短歌快路径): ppg, vec, f0, pd, mel
  ori: f0, pd (f0_bins 目标)
任何缺失都打印出来并以非0退出 —— 训练一旦带着坏缓存启动, 会在第一个 batch 崩。
"""
import sys
import numpy as np
from pathlib import Path

C = Path(sys.argv[1] if len(sys.argv) > 1 else "/mnt/nvme1n1/audio_edit/cache")
NEED = {
    "timeshift_svc": ["rvq_codes", "ppg", "vec", "f0", "pd", "mel"],
    "outtune":       ["rvq_codes", "ppg", "vec", "f0", "pd", "mel"],
    "ori":           ["rvq_codes", "f0", "pd"],
}

ids = [l.strip() for l in (C / "ids.txt").read_text().splitlines() if l.strip()]
print(f"ids.txt = {len(ids)} 个 id")

fail = 0
for ds, keys in NEED.items():
    missing_keys = 0
    no_file = 0
    examples = []
    for sid in ids:
        p = C / ds / f"{sid}.npz"
        if not p.exists():
            no_file += 1
            if len(examples) < 3:
                examples.append(f"{sid}(无文件)")
            continue
        with np.load(p, allow_pickle=False) as z:
            lack = [k for k in keys if k not in z.files]
            if lack:
                missing_keys += 1
                if len(examples) < 3:
                    examples.append(f"{sid}(缺{','.join(lack)})")
    status = "OK" if (missing_keys == 0 and no_file == 0) else "FAIL"
    print(f"  {ds:<14} {status}  无文件={no_file} 缺key={missing_keys}  {examples}")
    if status == "FAIL":
        fail += 1

# 磁盘余量(训练本身不写大文件, 但 ckpt + loss csv 要几百 MB)
import shutil
for d in ("/mnt/nvme1n1", "/mnt/nvme0n1p1"):
    t, u, f = shutil.disk_usage(d)
    print(f"  {d}: 余 {f/1e9:.0f} GB")

print("\nREADY" if fail == 0 else f"\nNOT_READY ({fail} 路不齐)")
sys.exit(0 if fail == 0 else 1)
