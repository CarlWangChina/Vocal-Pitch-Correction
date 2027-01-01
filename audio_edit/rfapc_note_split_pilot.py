#!/usr/bin/env python3
# note_split_pilot.py — reference-free 修音试验第 1 步：从 rmvpe f0 曲线切音符（50 首试点）
# 输出: pilot_report.json（逐首+汇总指标）+ 3 首示例音符清单
# 用法: python note_split_pilot.py <ids_file> <n_songs> <out_json>
import numpy as np, json, sys, os
from scipy.ndimage import median_filter

HOP = 0.01  # 100Hz

def st_dist(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        d = 12 * np.log2(np.asarray(a, dtype=np.float64) / np.asarray(b, dtype=np.float64))
    return d

def split_chunk(f, chunk, st_tol, win, min_frames):
    """贪心窗口中位数分组: 锚点=组起点的局部中位数, 后续帧在 st_tol 内并入。"""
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
    """f0 曲线 -> [(start_f, end_f_excl, med_f0)]。合并间隔<=merge_gap 帧的同音邻段。"""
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
    # 合并被短间隙打断的同音段（间隙 <= merge_gap 帧且两侧中位差 <= 0.6st）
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

def cents_to_nearest_semitone(freq):
    midi = 69 + 12 * np.log2(freq / 440.0)
    return np.abs(midi - np.round(midi)) * 100.0

def main():
    ids_file, n_songs, out_json = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    root = "/data/nfs/xiaoyu/audio_edit/pitch_dit_data/batch12"
    ids = [l.strip() for l in open(ids_file) if l.strip()][:n_songs]
    per_song, all_note_durs, all_cents, all_notes = [], [], [], 0
    examples = {}
    for sid in ids:
        d = os.path.join(root, sid)
        try:
            f0 = np.load(os.path.join(d, "f0.npy"))
            conf = np.load(os.path.join(d, "conf.npy"))
        except Exception as e:
            per_song.append({"id": sid, "error": str(e)}); continue
        n_frames = len(f0)
        voiced = int(((f0 > 0) & (conf >= 0.5)).sum())
        notes = segment(f0, conf)
        covered = sum(e - s for s, e, _ in notes)
        durs = [(e - s) * HOP for s, e, _ in notes]
        cents = cents_to_nearest_semitone(np.array([m for _, _, m in notes])) if notes else np.array([])
        all_note_durs += durs; all_cents += cents.tolist(); all_notes += len(notes)
        rec = {"id": sid, "dur_s": round(n_frames * HOP, 1), "voiced_pct": round(100 * voiced / max(n_frames, 1), 1),
               "n_notes": len(notes), "note_cov_pct": round(100 * covered / max(voiced, 1), 1),
               "note_med_s": round(float(np.median(durs)), 2) if durs else None,
               "cents_p50": round(float(np.percentile(cents, 50)), 1) if len(cents) else None,
               "cents_p90": round(float(np.percentile(cents, 90)), 1) if len(cents) else None}
        per_song.append(rec)
        if len(examples) < 3 and notes:
            examples[sid] = [{"t0": round(s * HOP, 2), "t1": round(e * HOP, 2),
                              "midi": round(69 + 12 * np.log2(m / 440.0), 2)} for s, e, m in notes[:60]]
    durs = np.array(all_note_durs); cents = np.array(all_cents)
    hb = {"lt100": int((durs < 0.1).sum()), "100_300": int(((durs >= 0.1) & (durs < 0.3)).sum()),
          "300_800": int(((durs >= 0.3) & (durs < 0.8)).sum()), "800_2000": int(((durs >= 0.8) & (durs < 2.0)).sum()),
          "gt2000": int((durs >= 2.0).sum())}
    agg = {"n_songs": len([p for p in per_song if "error" not in p]), "errors": len([p for p in per_song if "error" in p]),
           "total_notes": all_notes, "notes_per_song": round(all_notes / max(len(ids), 1), 1),
           "note_dur_med_s": round(float(np.median(durs)), 3) if len(durs) else None,
           "note_dur_p10_p90_s": [round(float(np.percentile(durs, 10)), 3), round(float(np.percentile(durs, 90)), 3)] if len(durs) else None,
           "dur_hist": hb,
           "cents_to_semitone_p50": round(float(np.percentile(cents, 50)), 1) if len(cents) else None,
           "cents_to_semitone_p90": round(float(np.percentile(cents, 90)), 1) if len(cents) else None,
           "coverage_med_pct": round(float(np.median([p["note_cov_pct"] for p in per_song if "note_cov_pct" in p])), 1)}
    json.dump({"aggregate": agg, "per_song": per_song, "examples": examples}, open(out_json, "w"), ensure_ascii=False, indent=1)
    print(json.dumps(agg, ensure_ascii=False, indent=1))
    print("EXAMPLES:", json.dumps({k: v[:8] for k, v in examples.items()}, ensure_ascii=False)[:1200])

if __name__ == "__main__":
    main()
