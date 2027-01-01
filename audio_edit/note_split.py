#!/usr/bin/env python3
# note_split.py — 从 rmvpe f0(100Hz)+conf 曲线切音符；供 build_corpus / pilot 复用
import numpy as np

HOP = 0.01  # 100Hz

def st_dist(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        d = 12 * np.log2(np.asarray(a, dtype=np.float64) / np.asarray(b, dtype=np.float64))
    return d

def split_chunk(f, chunk, st_tol, win, min_frames):
    out = []
    n = len(chunk)
    i = 0
    w2 = win // 2
    while i < n:
        lo = max(0, i - w2); hi = min(n, i + w2 + 1)
        med = float(np.median(f[chunk[lo:hi]]))
        j = i + 1
        while j < n:
            d = abs(st_dist(f[chunk[j]], med))
            if np.isfinite(d) and d <= st_tol:
                j += 1
            else:
                break
        if j - i >= min_frames:
            seg = chunk[i:j]
            out.append((int(seg[0]), int(seg[-1]) + 1, float(np.median(f[seg]))))
        i = j
    return out

def segment(f0, conf, conf_min=0.5, st_tol=1.0, win=17, min_frames=4, max_run=200, merge_gap=3):
    """f0 曲线 -> [(start_f, end_f_excl, med_f0)]。"""
    f = f0.astype(np.float64).copy()
    voiced = (f > 0) & (conf >= conf_min)
    idx = np.flatnonzero(voiced)
    if len(idx) == 0:
        return []
    runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    notes = []
    for run in runs:
        if len(run) < min_frames:
            continue
        for s in range(0, len(run), max_run):
            chunk = run[s:s + max_run]
            if len(chunk) >= min_frames:
                notes += split_chunk(f, chunk, st_tol, win, min_frames)
    if not notes:
        return []
    merged = [list(notes[0])]
    for st_, en_, med_ in notes[1:]:
        prev = merged[-1]
        gap = st_ - prev[1]
        if 0 < gap <= merge_gap and abs(st_dist(med_, prev[2])) <= 0.6:
            prev[1] = en_
            seg = f[prev[0]:prev[1]]
            prev[2] = float(np.median(seg))
        else:
            merged.append([st_, en_, med_])
    return [tuple(x) for x in merged]

def notes_from_song(f0, conf, min_frames_out=10):
    """切分后过滤 <100ms，返回 [(start_f, dur_f, midi_f)]（midi 浮点）。"""
    notes = segment(f0, conf)
    out = []
    for s, e, med in notes:
        if e - s >= min_frames_out:
            midi = 69.0 + 12.0 * np.log2(med / 440.0)
            out.append((s, e - s, float(midi)))
    return out
