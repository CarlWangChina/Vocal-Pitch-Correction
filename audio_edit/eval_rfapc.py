#!/usr/bin/env python3
# eval_rfapc.py — 在 holdout 语料上评估决策层（损坏-修复）,照 RF-SPC 表口径
# 口径: 只对被损坏音符统计 acc(<0.5st)/mae(cents); 对未损坏音符统计 fpr(被移动>0.5st)
# 额外: 每 cor 模式分桶(±1st 近错/跳音/大偏), 每音符规则定位
# 用法: python eval_rfapc.py <ckpt> <holdout.jsonl> [n_eval]
import numpy as np, json, sys, torch
sys.path.insert(0, "/data/nfs/xiaoyu/audio_edit")
from train_rfapc import DecisionNet, CorruptRestore, collate
from torch.utils.data import DataLoader

def main():
    ckpt, holdout = sys.argv[1], sys.argv[2]
    n_eval = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    dev = "cuda" if torch.cuda.is_available() else "cpu"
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
    dl = DataLoader(ds, batch_size=8, shuffle=False, num_workers=2, collate_fn=collate)
    model = DecisionNet().to(dev)
    sd = torch.load(ckpt, map_location=dev)
    if "model" in sd:
        sd = sd["model"]
    model.load_state_dict(sd)
    model.eval()
    agg = {"n": 0, "cor_acc": [], "cor_mae_c": [], "ok_fpr": [], "recall": [],
           "bucket": {k: [] for k in ["near1", "mid", "big"]}, "note_acc": [], "note_fpr": []}
    with torch.no_grad():
        for feats, delta, shift, fix, inp, clean, pad in dl:
            sp_, fp = model(feats.to(dev), pad.to(dev))
            fixp = (torch.sigmoid(fp) > 0.5).float().cpu()
            sh = sp_.cpu().argmax(-1).float() - 12.0
            corr = inp + sh * fixp
            voiced = pad == 0
            is_cor = (fix == 1) & voiced
            is_ok = (fix == 0) & voiced
            err = (corr - clean).abs()
            if is_cor.any():
                agg["cor_acc"].append((err[is_cor] < 0.5).float().mean().item())
                agg["cor_mae_c"].append((err[is_cor] * 100).mean().item())
                agg["recall"].append(fixp[is_cor].mean().item())
                for name, mask in [("near1", is_cor & (delta.abs() <= 1.01) & (delta.abs() > 0.01)),
                                   ("mid", is_cor & (delta.abs() > 1.01) & (delta.abs() <= 5.01)),
                                   ("big", is_cor & (delta.abs() > 5.01))]:
                    if mask.any():
                        agg["bucket"][name].append((err[mask] < 0.5).float().mean().item())
            if is_ok.any():
                agg["ok_fpr"].append(((corr - clean).abs()[is_ok] > 0.5).float().mean().item())
                moved = ((corr - inp).abs() > 0.5) & is_ok
                agg["note_fpr"].append(moved[is_ok].float().mean().item())
            agg["n"] += 1
    out = {
        "songs_eval": len(songs), "batches": agg["n"],
        "corrupted_acc<0.5st": round(float(np.mean(agg["cor_acc"])), 4),
        "corrupted_mae_cents": round(float(np.mean(agg["cor_mae_c"])), 1),
        "corrupted_recall(检测率)": round(float(np.mean(agg["recall"])), 4),
        "clean_fpr(误改>0.5st)": round(float(np.mean(agg["ok_fpr"])), 4),
        "clean_note_fpr(被碰过的干净音符%)": round(100 * float(np.mean(agg["note_fpr"])), 2),
        "acc_by_bucket": {k: round(float(np.mean(v)), 4) if v else None for k, v in agg["bucket"].items()},
    }
    print(json.dumps(out, ensure_ascii=False, indent=1))

if __name__ == "__main__":
    main()
