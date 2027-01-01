#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""phase 3 前置校验(不写任何产物):
  1) 加噪音频对 ids_complete 的覆盖率(训练缺一个 id 就会 RuntimeError)
  2) 三路 cache 现状与可回收空间
  3) 数据集类能否用 ot_route=outtune_noise 正常取到一个样本(需要 npz 已建好才会过)
  4) config 的两个改动是否已生效
用法: /home/w-4090/miniconda3/envs/acestep/bin/python phase3_precheck.py
"""
import json
import os
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))
CACHE = ROOT / "data/cache"
NOISE_M4A = ROOT / "data/audio_outtune_noise"

ok = True


def head(t):
    print("\n" + "=" * 68)
    print(t)
    print("=" * 68)


head("1) 加噪音频覆盖 ids_complete")
need = [l.strip() for l in open(CACHE / "ids_complete.txt") if l.strip()]
have = {p.name[:-4] for p in NOISE_M4A.glob("*.m4a")}
have |= {p.name[:-5] for p in NOISE_M4A.glob("*.m4a.part")}
miss = [i for i in need if i not in have]
print(f"ids_complete      : {len(need)}")
print(f"加噪已产出        : {len(have)}")
print(f"已覆盖训练需要的  : {len(need) - len(miss)} / {len(need)}")
if miss:
    ok = False
    print(f"!! 还缺 {len(miss)} 个: {miss[:10]}{' ...' if len(miss) > 10 else ''}")
else:
    print("OK: 训练需要的 id 全部有加噪音频")

logp = NOISE_M4A / "generate_full.log"
if logp.exists():
    txt = logp.read_text(errors="replace")
    failed = sorted(set(re.findall(r"\]\s+(\d+)\s+失败", txt)))
    print(f"生成失败 id       : {len(failed)} {failed[:6]}{' ...' if len(failed) > 6 else ''}")
    print(f"进度              : {re.findall(r'进度 [0-9]+/[0-9]+', txt)[-1:]}")

head("2) cache 现状 / 可回收")
for ds in ("ori", "timeshift", "outtune", "outtune_noise"):
    d = CACHE / ds
    n = len(list(d.glob("*.npz"))) if d.is_dir() else 0
    sz = shutil.disk_usage(str(d)).free if d.is_dir() else None
    print(f"  {ds:15s} {n:6d} npz")
du = shutil.disk_usage("/mnt/nvme1n1")
print(f"nvme1n1: 总 {du.total/1e9:.0f}G 用 {du.used/1e9:.0f}G 余 {du.free/1e9:.1f}G")
du0 = shutil.disk_usage("/mnt/nvme0n1p1")
print(f"nvme0n1p1: 总 {du0.total/1e9:.0f}G 用 {du0.used/1e9:.0f}G 余 {du0.free/1e9:.1f}G")

head("3) ot_route=outtune_noise 取样本")
sys.path.insert(0, str(ROOT / "audio_align_ace_rvq"))
try:
    import numpy as np  # noqa: F401
    from dataset import RvqAlignDataset
    ids = need[:2]
    ds = RvqAlignDataset(ids, CACHE, 750, is_train=False, seed=0, ot_route="outtune_noise")
    s = ds[0]
    for k, v in s.items():
        print(f"  {k:12s} {tuple(v.shape)} {v.dtype}")
    print("OK: 数据集可正常读 outtune_noise")
except Exception as e:  # noqa: BLE001
    ok = False
    print(f"!! 失败({type(e).__name__}): {e}")
    print("   (若提示缺 rvq_codes, 说明 outtune_noise 的 npz 还没编码, 属预期)")

head("4) 配置 (config_phase3.yaml; config.yaml 故意保持 phase 2 版不动)")
cfg = (ROOT / "audio_align_ace_rvq/config_phase3.yaml").read_text(encoding="utf-8")
for key, want in (("epochs", "10000"), ("ot_route", "outtune_noise")):
    got = re.search(rf"^\s*{key}:\s*(\S+)", cfg, re.M)
    val = got.group(1) if got else None
    mark = "OK" if val == want else "!!"
    if val != want:
        ok = False
    print(f"  {mark} {key} = {val} (期望 {want})")

print("\n" + ("全部通过" if ok else "有未通过项(见上面 !!)"))
sys.exit(0 if ok else 1)
