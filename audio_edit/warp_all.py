#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""四对统一流程(已验证口径):
  1) 16k 包络网格搜索时间映射 t_ref = a*t_user + b
  2) 48k 上做平移 + 变速不变调
  3) 在规整后的 48k ref 上测整曲调差, 移调(ref -> user 调门)
  4) 走后端 SVC(auto_align=false, ref 已规整)
输出 <stem>.final.wav
"""
import base64
import json
import os
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

BASE = "http://127.0.0.1:18000"
D = Path("/data/nfs/xiaoyu/audio_edit/test_audio/pairs_20261025")
OUT = Path("/data/nfs/xiaoyu/audio_edit/test_output/test_pairs_20261025")
OUT.mkdir(parents=True, exist_ok=True)
SR16, SR48, HZ = 16000, 48000, 20.0


def dec(p, sr):
    t = tempfile.mktemp(suffix=".wav")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(p), "-vn", "-ac", "1",
                    "-ar", str(sr), "-c:a", "pcm_s16le", t], check=True)
    y, _ = sf.read(t, dtype="float32")
    os.unlink(t)
    return y.astype(np.float32)


def envs(y, sr=SR16, hz=HZ):
    hop = int(round(sr / hz))
    n = len(y) // hop
    fr = y[:n * hop].reshape(n, hop)
    rms = np.sqrt((fr ** 2).mean(1)).astype(np.float64)
    on = np.maximum(np.diff(rms, prepend=rms[0]), 0.0)
    out = []
    for e in (rms, np.convolve(on, np.ones(3) / 3, "same")):
        sd = e.std()
        out.append((e - e.mean()) / sd if sd > 1e-12 else e * 0.0)
    return out[0], out[1]


def grid_search(wu, wr):
    ru, ou = envs(wu)
    rr, orr = envs(wr)

    def sc(eu, er, a, b):
        idx = (np.arange(len(eu)) / HZ * a + b) * HZ
        w = np.interp(idx, np.arange(len(er)), er, left=0.0, right=0.0)
        if w.std() < 1e-9:
            return -2.0
        return float(np.corrcoef(eu, w)[0, 1])

    best = (-2.0, 1.0, 0.0)
    for a in np.arange(0.80, 1.251, 0.02):
        for b in np.arange(-3.0, 3.01, 0.10):
            s = 0.5 * (sc(ru, rr, a, b) + sc(ou, orr, a, b))
            if s > best[0]:
                best = (s, float(a), float(b))
    a0, b0 = best[1], best[2]
    for a in np.arange(a0 - 0.03, a0 + 0.031, 0.01):
        for b in np.arange(b0 - 0.15, b0 + 0.151, 0.05):
            s = 0.5 * (sc(ru, rr, a, b) + sc(ou, orr, a, b))
            if s > best[0]:
                best = (s, float(a), float(b))
    return best[1], best[2], sc(ru, rr, 1.0, 0.0), sc(ru, rr, best[1], best[2])


def f0_semi(y, sr=SR16):
    f = librosa.pyin(y, fmin=60, fmax=1200, sr=sr, frame_length=1024,
                     hop_length=160)[0]
    s = 12 * np.log2(np.maximum(f, 1e-9) / 440.0)
    s[~np.isfinite(f)] = np.nan
    return s


def f0_search(wu16, wr16):
    """扣掉整曲调差后的 f0 走向相关 —— 比包络目标稳(停顿/平段不退化)。"""
    su, sref = f0_semi(wu16), f0_semi(wr16)
    hz = 100.0

    def sc(a, b):
        idx = (np.arange(len(su)) / hz * a + b) * hz
        sw = np.interp(idx, np.arange(len(sref)), sref, left=np.nan, right=np.nan)
        m = np.isfinite(su) & np.isfinite(sw)
        if m.sum() < 300:
            return -2.0
        d = sw[m] - su[m]
        r = d - np.median(d)
        if r.std() < 1e-9:
            return -2.0
        return float(np.corrcoef(su[m] - np.median(su[m]),
                                 sw[m] - np.median(sw[m]))[0, 1])

    base = sc(1.0, 0.0)
    best = (-2.0, 1.0, 0.0)
    for a in np.arange(0.85, 1.161, 0.01):
        for b in np.arange(-3.0, 3.01, 0.05):
            s = sc(a, b)
            if s > best[0]:
                best = (s, float(a), float(b))
    s, a, b = best
    for a2 in np.arange(a - 0.02, a + 0.021, 0.005):
        for b2 in np.arange(b - 0.1, b + 0.101, 0.02):
            s2 = sc(a2, b2)
            if s2 > s:
                s, a, b = s2, float(a2), float(b2)
    return a, b, base, s


def combined_search(wu16, wr16):
    """包络 + f0 走向 两个目标加权合并。

    单独用包络: 停顿多/幅度平的段落会退化(211606 只到 0.19);
    单独用 f0: 存在八度/倍周期歧义(211650 会把 b 拉到 -1.6, 与"ref 起步更早"矛盾)。
    两者合并后互相约束。
    """
    ru, ou = envs(wu16)
    rr, orr = envs(wr16)
    su, sref = f0_semi(wu16), f0_semi(wr16)

    def env_sc(eu, er, a, b):
        idx = (np.arange(len(eu)) / HZ * a + b) * HZ
        w = np.interp(idx, np.arange(len(er)), er, left=0.0, right=0.0)
        if w.std() < 1e-9:
            return -2.0
        return float(np.corrcoef(eu, w)[0, 1])

    def f0_sc(a, b):
        idx = (np.arange(len(su)) / 100.0 * a + b) * 100.0
        sw = np.interp(idx, np.arange(len(sref)), sref, left=np.nan, right=np.nan)
        m = np.isfinite(su) & np.isfinite(sw)
        if m.sum() < 300:
            return -2.0
        return float(np.corrcoef(su[m] - np.median(su[m]),
                                 sw[m] - np.median(sw[m]))[0, 1])

    def sc(a, b):
        return 0.5 * (env_sc(ru, rr, a, b) + env_sc(ou, orr, a, b)) + 0.5 * f0_sc(a, b)

    base = sc(1.0, 0.0)
    best = (-9.0, 1.0, 0.0)
    for a in np.arange(0.85, 1.161, 0.02):
        for b in np.arange(-3.0, 3.01, 0.10):
            s = sc(a, b)
            if s > best[0]:
                best = (s, float(a), float(b))
    a0, b0 = best[1], best[2]
    for a in np.arange(a0 - 0.03, a0 + 0.031, 0.005):
        for b in np.arange(b0 - 0.15, b0 + 0.151, 0.02):
            s = sc(a, b)
            if s > best[0]:
                best = (s, float(a), float(b))
    return best[1], best[2], base, best[0]


def key_off(wu16, wr16):
    fmin, fmax = 60.0, 1200.0
    fu = librosa.pyin(wu16, fmin=fmin, fmax=fmax, sr=SR16, frame_length=1024,
                      hop_length=160)[0]
    fr = librosa.pyin(wr16, fmin=fmin, fmax=fmax, sr=SR16, frame_length=1024,
                      hop_length=160)[0]
    n = min(len(fu), len(fr))
    m = np.isfinite(fu[:n]) & np.isfinite(fr[:n]) & (fu[:n] > 0) & (fr[:n] > 0)
    if m.sum() < 200:
        return 0.0
    return float(np.median(12 * np.log2(fr[:n][m] / fu[:n][m])))


rep = {}
for u in sorted(D.glob("*.m4a")):
    if "_ref" in u.name:
        continue
    stem = u.name[:-4]
    ref = next(D.glob(f"{stem}__ref*_seg.m4a"))
    wu16, wr16 = dec(u, SR16), dec(ref, SR16)
    a, b, s0, s1 = combined_search(wu16, wr16)

    # 48k 上规整
    w48 = dec(ref, SR48)
    if b >= 0:
        w48 = w48[int(round(b * SR48)):]
    else:
        w48 = np.concatenate([np.zeros(int(round(-b * SR48)), np.float32), w48])
    if abs(a - 1.0) > 1e-3:
        w48 = librosa.effects.time_stretch(w48, rate=a)
    n48 = int(round(len(wu16) / SR16 * SR48))
    w48 = w48[:n48] if len(w48) > n48 else np.pad(w48, (0, n48 - len(w48)))
    tmp = D / f"{stem}__w.wav"
    sf.write(tmp, w48, SR48, subtype="PCM_16")

    ko = key_off(wu16, dec(tmp, SR16))
    if abs(ko) > 0.05:
        w48p = librosa.effects.pitch_shift(w48, sr=SR48, n_steps=-ko)
        sf.write(tmp, w48p, SR48, subtype="PCM_16")

    body = {"user_audio_path": str(u), "ref_audio_path": str(tmp),
            "svc": True, "auto_align": False}
    req = urllib.request.Request(BASE + "/align", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            d = json.loads(r.read().decode())
    except Exception as e:
        print(f"{stem}: 服务失败 {e}", flush=True)
        continue
    outp = OUT / f"{stem}.final.wav"
    outp.write_bytes(base64.b64decode(d.pop("audio_base64", "")))
    rep[stem] = {"a": round(a, 4), "b": round(b, 3), "key_off": round(ko, 2),
                 "env_s0": round(s0, 3), "env_s1": round(s1, 3),
                 "elapsed_s": round(time.time() - t0, 1)}
    print(f"{stem}: a={a:.3f} b={b:+.2f}s 调差 {ko:+.1f}半音 "
          f"env {s0:+.2f}->{s1:+.2f} | {time.time()-t0:.0f}s -> {outp.name}",
          flush=True)

(D / "final_params.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2))
print("完成")
