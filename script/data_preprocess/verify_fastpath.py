#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""最终验证: 补丁后的 librosa.load 与原始 librosa.load 在真实 m4a 上的一致性 + 加速。
用法: REF=1 存参考; 不带 REF 则加载补丁后比对。多文件。"""
import json
import os
import sys
import time

import numpy as np
import librosa

FILES = sys.argv[1:]
OUT = "/tmp/fp_ref.json"

if os.environ.get("REF") == "1":
    ref = {}
    for f in FILES:
        t0 = time.time(); y, sr = librosa.load(f, sr=16000); dt = time.time() - t0
        ref[f] = {"n": len(y), "sr": int(sr), "sum": float(y.sum()),
                  "dt": dt, "y": [float(v) for v in y[:200]]}
        print(f"[参考] {os.path.basename(f)[:16]} {dt:.3f}s n={len(y)}")
    json.dump(ref, open(OUT, "w"))
    sys.exit(0)

import audio_convert as ac  # noqa: E402,F401
ref = json.load(open(OUT))
tot_old = tot_new = 0.0
bad = 0
for f in FILES:
    t0 = time.time(); y, sr = librosa.load(f, sr=16000); dt = time.time() - t0
    r = ref[f]
    head_old = np.array(r["y"]); head_new = y[:200]
    dev = float(np.max(np.abs(head_new - head_old))) if len(head_new) == len(head_old) else 9.9
    ok = (len(y) == r["n"] and sr == r["sr"] and dev < 1e-4)
    bad += (not ok)
    tot_old += r["dt"]; tot_new += dt
    print(f"{'OK ' if ok else 'BAD'} {os.path.basename(f)[:16]}  "
          f"{r['dt']:.3f}s -> {dt:.3f}s  n={len(y)}=={r['n']} sum {r['sum']:.5f}->{y.sum():.5f}  "
          f"前200样本最大偏差 {dev:.2e}")
print(f"\n合计: {tot_old:.2f}s -> {tot_new:.2f}s  ({tot_old/max(tot_new,1e-9):.1f}x)  "
      f"不一致 {bad}/{len(FILES)}")
