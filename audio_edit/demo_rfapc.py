#!/usr/bin/env python3
# demo_rfapc.py — reference-free 修音端到端 demo：
#   holdout 选 N 首 → 人工造跑调(f0 曲线上改) → fastyin 重提 f0(模拟真实提取) → 模型修 → 报数 + WORLD 重合成音频
# 用法: python demo_rfapc.py <ckpt> <holdout.jsonl> <out_dir> [n=3] [--resynth]
import numpy as np, json, sys, os, argparse, random
import torch
sys.path.insert(0, "/data/nfs/xiaoyu/audio_edit")
from train_rfapc import DecisionNet, CorruptRestore
from note_split import segment

ROOT = "/data/nfs/xiaoyu/audio_edit/pitch_dit_data/batch12"

def corrupt_midi(midi, rng):
    u = rng.random()
    if u < 0.70:
        return midi + rng.choice([-3, -2, -1, 1, 2, 3])
    elif u < 0.85:
        return midi + rng.choice([-5, -4, -3, 3, 4, 5, 7, -7])
    else:
        return midi + rng.choice([-12, -10, 10, 12])

def apply_corruption(f0, notes, rng, rate=0.20):
    """在 f0 曲线上把选中音符的帧 f0 置为 corrupt midi 的 Hz（近似真实跑调: 平移整段）。"""
    f0c = f0.copy()
    idxs = [i for i in range(len(notes)) if rng.random() < rate]
    if not idxs:
        idxs = [rng.randrange(len(notes))]
    truth = []  # (s,e,cor_midi,clean_midi)
    for i in idxs:
        s, d, m = notes[i]
        s, e = int(s), int(s) + int(d)
        if e >= len(f0c):
            continue
        cm = corrupt_midi(m, rng)
        hz = 440.0 * 2 ** ((cm - 69) / 12)
        # 平移幅度限制在该段原 f0 可行范围
        seg = f0c[s:e]
        ok = seg > 0
        if not ok.any():
            continue
        f0c[s:e][ok] = hz
        truth.append((s, e, cm, m))
    return f0c, truth

def resample_f0(f0_100, T_target):
    if len(f0_100) == T_target:
        return f0_100
    x = np.arange(len(f0_100)) * T_target / len(f0_100)
    xi = np.arange(T_target)
    return np.interp(xi, x, f0_100)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt"); ap.add_argument("holdout"); ap.add_argument("out_dir")
    ap.add_argument("n", nargs="?", type=int, default=3)
    ap.add_argument("--resynth", action="store_true")
    ap.add_argument("--max-notes", type=int, default=768)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rng = random.Random(42)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = DecisionNet().to(dev)
    sd = torch.load(args.ckpt, map_location=dev)
    model.load_state_dict(sd["model"] if "model" in sd else sd)
    model.eval()

    songs = []
    with open(args.holdout) as f:
        for line in f:
            songs.append(json.loads(line))
    rng.shuffle(songs)

    agg = {"n_cor": 0, "acc": [], "mae_c": [], "fpr": [], "recall": []}
    report = []
    for rec in songs:
        if len(report) >= args.n:
            break
        sid, notes = rec["id"], [x for x in rec["notes"] if x[1] >= 10]
        if len(notes) < 8:
            continue
        notes.sort(key=lambda x: x[0])
        if len(notes) > args.max_notes:
            notes = notes[:args.max_notes]
        d = os.path.join(ROOT, sid)
        f0 = np.load(os.path.join(d, "f0.npy"))
        conf = np.load(os.path.join(d, "conf.npy"))
        T = len(f0)
        f0c, truth = apply_corruption(f0, notes, rng)
        if not truth:
            continue
        # 模拟真实管线: 从损坏曲线重新提音符（同一 segment 逻辑）
        notes2 = segment(f0c, conf)
        notes2 = [(s, e - s, float(69 + 12 * np.log2(m / 440.0))) for s, e, m in notes2 if e - s >= 10]
        if len(notes2) < 8:
            continue
        # 构造模型输入特征（与 CorruptRestore 相同）
        starts = np.array([x[0] for x in notes2], dtype=np.float64)
        durs = np.array([x[1] for x in notes2], dtype=np.float64)
        inp = np.array([x[2] for x in notes2], dtype=np.float64)
        cents_off = 100.0 * (inp - np.round(inp))
        gaps = np.clip(np.diff(starts, prepend=starts[0]), 0, 500)
        feats = np.stack([(inp - 60) / 12, cents_off / 100, np.log(durs), np.log1p(gaps) / 5], 1).astype(np.float32)
        pad = np.zeros((1, len(notes2)), dtype=np.float32)
        with torch.no_grad():
            sp_, fp = model(torch.from_numpy(feats[None]).to(dev), torch.from_numpy(pad).to(dev))
        sh = sp_[0].cpu().argmax(-1).float().numpy() - 12.0
        fixp = (torch.sigmoid(fp[0].cpu()) > 0.5).numpy().astype(float)
        corr = inp + sh * fixp
        # 真值映射: 每个重提音符找重叠最大的 truth 段
        c_acc, c_err, c_rec = [], [], []
        ok_moved = 0; ok_n = 0
        truth_map = {}
        for s, e, cm, m in truth:
            for j, (s2, d2, m2) in enumerate(notes2):
                ov = min(e, s2 + d2) - max(s, s2)
                if ov > 0 and (j not in truth_map or ov > truth_map[j][0]):
                    truth_map[j] = (ov, cm, m)
        for j, (s2, d2, m2) in enumerate(notes2):
            if j in truth_map:
                _, cm, _ = truth_map[j]
                err = abs(corr[j] - cm)
                c_err.append(err * 100); c_acc.append(err < 0.5); c_rec.append(fixp[j] > 0.5)
            else:
                ok_n += 1
                if abs(corr[j] - m2) > 0.5:
                    ok_moved += 1
        agg["n_cor"] += len(c_acc)
        if c_acc: agg["acc"].append(np.mean(c_acc)); agg["mae_c"].append(np.mean(c_err)); agg["recall"].append(np.mean(c_rec))
        if ok_n: agg["fpr"].append(ok_moved / ok_n)
        report.append({"id": sid, "notes": len(notes2), "corrupted": len(truth),
                       "acc<0.5st": round(float(np.mean(c_acc)), 3) if c_acc else None,
                       "mae_cents": round(float(np.mean(c_err)), 1) if c_err else None,
                       "recall": round(float(np.mean(c_rec)), 3) if c_rec else None,
                       "clean_fpr": round(ok_moved / ok_n, 3) if ok_n else None})
        # ---- 重合成音频（可选）: corrupt f0 -> wav, corrected f0 -> wav ----
        if args.resynth:
            import pyworld as pw, soundfile as sf
            wav, sr = sf.read(os.path.join(d, "ori48k.wav"), dtype="float64")
            if wav.ndim > 1:
                wav = wav.mean(1)
            hop = sr // 100
            _t, tgrid = pw.dio(wav, sr, frame_period=hop / sr * 1000)
            n = min(len(tgrid), len(f0c))
            f0_w = np.zeros(len(tgrid)); f0_w[:n] = resample_f0(f0c, len(tgrid))[:n]
            sp = pw.cheaptrick(wav, f0_w, tgrid, sr); ap = pw.d4c(wav, f0_w, tgrid, sr)
            wav_cor = pw.synthesize(f0_w, sp, ap, sr, frame_period=hop / sr * 1000)
            # corrected: 把模型判为 fix 的重提音符段 f0 换成 corr midi
            f0_fix = f0_w.copy()
            for j, (s2, d2, m2) in enumerate(notes2):
                if fixp[j] > 0.5 and abs(corr[j] - m2) > 0.05:
                    a, b = int(s2), min(int(s2 + d2), len(tgrid))
                    if a >= len(tgrid) or b <= a:
                        continue
                    hz = 440.0 * 2 ** ((corr[j] - 69) / 12)
                    seg = f0_fix[a:b]
                    ok = seg > 0
                    seg[ok] = hz
            wav_fix = pw.synthesize(f0_fix, sp, ap, sr, frame_period=hop / sr * 1000)
            sf.write(os.path.join(args.out_dir, f"{sid}_corrupt.wav"), wav_cor[:len(wav)].astype(np.float32), sr)
            sf.write(os.path.join(args.out_dir, f"{sid}_fixed.wav"), wav_fix[:len(wav)].astype(np.float32), sr)
    print(json.dumps({"aggregate": {"corrupted_notes": agg["n_cor"],
                                    "acc<0.5st": round(float(np.mean(agg["acc"])), 4) if agg["acc"] else None,
                                    "mae_cents": round(float(np.mean(agg["mae_c"])), 1) if agg["mae_c"] else None,
                                    "recall": round(float(np.mean(agg["recall"])), 4) if agg["recall"] else None,
                                    "clean_fpr": round(float(np.mean(agg["fpr"])), 4) if agg["fpr"] else None},
                      "per_song": report}, ensure_ascii=False, indent=1))

if __name__ == "__main__":
    main()
