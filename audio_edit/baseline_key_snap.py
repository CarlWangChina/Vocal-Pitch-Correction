#!/usr/bin/env python3
# baseline_key_snap.py — Key Snapping 基线（与模型同一损坏协议、同一指标）
# 做法: 音级直方图 × Krumhansl-Kessler 24 调性模板估调 → 所有离调音符吸附到最近调内音级
# 用法: python baseline_key_snap.py <holdout.jsonl> [n_eval=200]
import numpy as np, json, sys, torch
sys.path.insert(0, "/data/nfs/xiaoyu/audio_edit")
from train_rfapc import CorruptRestore, collate

# Krumhansl-Kessler 音级权重
KK_MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KK_MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

def estimate_key(midi, durs):
    """音级直方图(按时值加权)与 24 个调模板相关, 返回调内音级集合。"""
    hist = np.zeros(12)
    for m, d in zip(midi, durs):
        hist[int(round(m)) % 12] += d
    if hist.sum() == 0:
        return set(range(12))
    best_r, best_scale = -2, None
    for tonic in range(12):
        for prof, is_min in [(KK_MAJ, 0), (KK_MIN, 1)]:
            r = np.corrcoef(hist, np.roll(prof, tonic))[0, 1]
            if r > best_r:
                best_r = r
                st = {0, 2, 4, 5, 7, 9, 11} if not is_min else {0, 2, 3, 5, 7, 8, 10}
                best_scale = {(t + tonic) % 12 for t in st}
    return best_scale

def main():
    holdout = sys.argv[1]
    n_eval = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    songs = []
    with open(holdout) as f:
        for i, line in enumerate(f):
            if i >= n_eval:
                break
            r = json.loads(line)
            notes = [(s, d, m) for (s, d, m) in r["notes"] if d >= 10]
            if len(notes) >= 8:
                notes.sort(key=lambda x: x[0])
                songs.append(notes)
    ds = CorruptRestore(songs, max_notes=768, seed=777)
    dl = torch.utils.data.DataLoader(ds, batch_size=8, shuffle=False, num_workers=0, collate_fn=collate)
    agg = {"n": 0, "cor_acc": [], "cor_mae_c": [], "ok_fpr": [],
           "bucket": {k: [] for k in ["near1", "mid", "big"]}}
    for feats, delta, shift, fix, inp, clean, pad in dl:
        B, T = inp.shape
        for b in range(B):
            v = (pad[b] == 0).numpy()
            n = int(v.sum())
            inp_np = inp[b, :n].numpy().astype(np.float64)
            durs = np.exp(feats[b, :n, 2].numpy() * 1.0)  # log(dur) 特征还原
            scale = estimate_key(inp_np, durs)
            # 吸附: 每个音符到最近调内 midi
            corr = inp_np.copy()
            for j, m in enumerate(inp_np):
                cands = []
                for pc in scale:
                    base = round(m) - ((round(m) - pc) % 12)
                    for cand in (base - 12, base, base + 12):
                        if abs(cand - m) <= 6:
                            cands.append(cand)
                if cands:
                    best = min(cands, key=lambda c: abs(c - m))
                    if abs(best - m) > 0.05:  # 只动明显离调的
                        corr[j] = best
            is_cor = (fix[b, :n] == 1).numpy()
            err = np.abs(corr - clean[b, :n].numpy())
            if is_cor.any():
                agg["cor_acc"].append((err[is_cor] < 0.5).mean())
                agg["cor_mae_c"].append((err[is_cor] * 100).mean())
                d = delta[b, :n].numpy()
                for name, mask in [("near1", is_cor & (np.abs(d) <= 1.01) & (np.abs(d) > 0.01)),
                                   ("mid", is_cor & (np.abs(d) > 1.01) & (np.abs(d) <= 5.01)),
                                   ("big", is_cor & (np.abs(d) > 5.01))]:
                    if mask.any():
                        agg["bucket"][name].append((err[mask] < 0.5).mean())
            ok = ~is_cor
            if ok.any():
                agg["ok_fpr"].append((err[ok] > 0.5).mean())
        agg["n"] += 1
    out = {
        "batches": agg["n"],
        "corrupted_acc<0.5st": round(float(np.mean(agg["cor_acc"])), 4),
        "corrupted_mae_cents": round(float(np.mean(agg["cor_mae_c"])), 1),
        "clean_fpr(误改>0.5st)": round(float(np.mean(agg["ok_fpr"])), 4),
        "acc_by_bucket": {k: round(float(np.mean(v)), 4) if v else None for k, v in agg["bucket"].items()},
    }
    print(json.dumps(out, ensure_ascii=False, indent=1))

if __name__ == "__main__":
    main()
