#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""四对 final 输出的客观核验: 与 user / 与(规整后的)ref 的 f0 走向相关。

关键: "vs_ref" 必须用该输出实际使用的、规整后的 ref(*__w.wav),
不能用别的 b 参数做出的参照 —— 否则指标本身是错的。
"""
import json
import os
import subprocess
import tempfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

D = Path("/data/nfs/xiaoyu/audio_edit/test_audio/pairs_20261025")
OUT = Path("/data/nfs/xiaoyu/audio_edit/test_output/test_pairs_20261025")
SR = 24000


def dec(p, sr=SR):
    t = tempfile.mktemp(suffix=".wav")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(p), "-vn", "-ac", "1",
                    "-ar", str(sr), "-c:a", "pcm_s16le", t], check=True)
    y, _ = sf.read(t, dtype="float32")
    os.unlink(t)
    return y.astype(np.float32)


def semi(y, sr=SR):
    f = librosa.pyin(y, fmin=60, fmax=1200, sr=sr, frame_length=2048,
                     hop_length=sr // 100)[0]
    s = 12 * np.log2(np.maximum(f, 1e-9) / 440.0)
    s[~np.isfinite(f)] = np.nan
    return s


def st(a, b):
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 200:
        return None
    d = b[m] - a[m]
    off = float(np.median(d))
    r = d - off
    return {"off": round(off, 2),
            "iqr": round(float(np.percentile(r, 75) - np.percentile(r, 25)), 2),
            "frac2": round(float((np.abs(r) <= 2).mean()), 3),
            "corr": round(float(np.corrcoef(a[m], b[m])[0, 1]), 3)}


rep = {}
for u in sorted(D.glob("*.m4a")):
    if "_ref" in u.name:
        continue
    stem = u.name[:-4]
    wu = semi(dec(u))
    wr = semi(dec(D / f"{stem}__w.wav"))     # 该对实际使用的规整 ref
    out = OUT / f"{stem}.final.wav"
    wo = semi(dec(out))
    rep[stem] = {
        "input_user_vs_ref": st(wu, wr),
        "out_vs_user": st(wu, wo),
        "out_vs_ref": st(wr, wo),
        "dur": round(len(dec(out)) / SR, 2),
    }
    r = rep[stem]
    print(f"{stem} (dur {r['dur']}s)")
    print(f"  输入 user~ref : corr={r['input_user_vs_ref']['corr']:+.3f} "
          f"IQR={r['input_user_vs_ref']['iqr']:.2f} ±2st={r['input_user_vs_ref']['frac2']*100:.0f}%")
    print(f"  输出 ~user    : corr={r['out_vs_user']['corr']:+.3f} "
          f"IQR={r['out_vs_user']['iqr']:.2f} ±2st={r['out_vs_user']['frac2']*100:.0f}%")
    print(f"  输出 ~ref     : corr={r['out_vs_ref']['corr']:+.3f} "
          f"IQR={r['out_vs_ref']['iqr']:.2f} ±2st={r['out_vs_ref']['frac2']*100:.0f}%",
          flush=True)

(OUT / "verify_final.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2))
print("完成")
