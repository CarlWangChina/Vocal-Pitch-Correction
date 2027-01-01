#!/usr/bin/env python3
# train_rfapc.py — reference-free APC 决策层（损坏-修复对训练，动态增广）
# 输入: corpus_train.jsonl（音符序列 [(start_f, dur_f, midi_f)]）
# 模型: TransformerEncoder d256 L6 H8; 每音符特征 4 维; 输出半音位移分类(-12..+12, 25类) + fix 二分类
# v2: 回归头 → 分类头（离散半音位移 CE），30% 损坏加 ±0.4st 抖动；干净音符也训 CE(权0.15, 目标位移0)
# 用法: python train_rfapc.py <corpus_train.jsonl> <out_dir> [--steps N] [--batch 8] [--max-notes 768]
import numpy as np, json, sys, os, math, time, argparse, random
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ---------------- data ----------------
def load_corpus(path, max_songs=None):
    songs = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            notes = [(s, d, m) for (s, d, m) in r["notes"] if d >= 10]
            if len(notes) >= 8:
                notes.sort(key=lambda x: x[0])
                songs.append(notes)
            if max_songs and len(songs) >= max_songs:
                break
    return songs

class CorruptRestore(Dataset):
    """训练时动态造跑调: 20% 音符损坏(70% ±1-3st / 15% 调内乱跳 / 15% 大偏), 30% 损坏连成 2-4 音符片。
    pretrain 模式: 掩码率升到 mask_rate(默认0.40), 不分连片, 全部音符都算 CE(未掩码权0.05)。"""
    def __init__(self, songs, max_notes=768, seed=0, mask_rate=0.20, pretrain=False):
        self.songs = songs
        self.max_notes = max_notes
        self.rng = random.Random(seed)
        self.mask_rate = mask_rate
        self.pretrain = pretrain

    def __len__(self):
        return len(self.songs)

    def _corrupt_one(self, midi, rng):
        u = rng.random()
        if u < 0.70:   # 近距离错: 主要 ±1 半音（真实跑调最常见）
            k = rng.choice([-3, -2, -1, 1, 2, 3])
            return midi + k
        elif u < 0.85: # 调内乱跳（唱错词位/跑调到邻近音级）
            return midi + rng.choice([-5, -4, -3, 3, 4, 5, 7, -7])
        else:          # 大偏（八度类/严重跑调）
            return midi + rng.choice([-12, -10, 10, 12])

    def _jit(self, midi, rng):
        """30% 损坏加微抖动: 跑调音不必精确落半音格（真实跑调特征可检测）。"""
        return midi + rng.uniform(-0.4, 0.4)

    def __getitem__(self, i):
        rng = random.Random(self.rng.randrange(1 << 30))
        notes = self.songs[i]
        if len(notes) > self.max_notes:
            off = rng.randrange(0, len(notes) - self.max_notes + 1)
            notes = notes[off:off + self.max_notes]
        n = len(notes)
        starts = np.array([x[0] for x in notes], dtype=np.float64)
        durs = np.array([x[1] for x in notes], dtype=np.float64)
        clean = np.array([x[2] for x in notes], dtype=np.float64)
        inp = clean.copy()
        fix = np.zeros(n, dtype=np.float32)
        # 选损坏音符；pretrain: 简单随机高掩码率；finetune: 含连片
        n_cor = max(1, int(n * self.mask_rate))
        idx_all = list(range(n))
        rng.shuffle(idx_all)
        corrupted = set()
        for idx in idx_all:
            if len(corrupted) >= n_cor:
                break
            if idx in corrupted:
                continue
            corrupted.add(idx)
            if (not self.pretrain) and rng.random() < 0.30:  # 连片(仅 finetune)
                run_len = rng.randint(1, 3)  # 共 2-4 个
                for k in range(1, run_len + 1):
                    j = idx + k
                    if j < n and len(corrupted) < n_cor:
                        corrupted.add(j)
        for idx in corrupted:
            v = self._corrupt_one(clean[idx], rng)
            if rng.random() < 0.30:
                v = self._jit(v, rng)
            inp[idx] = v
            fix[idx] = 1.0
        delta = (clean - inp).astype(np.float32)
        # 半音位移真值（用于分类头）
        shift = np.rint(delta).astype(np.int64)  # 目标位移, -12..12
        shift = np.clip(shift + 12, 0, N_SHIFT - 1)
        # 特征
        cents_off = 100.0 * (inp - np.round(inp))
        gaps = np.diff(starts, prepend=starts[0])
        gaps = np.clip(gaps, 0, 500)
        feats = np.stack([
            (inp - 60.0) / 12.0,
            cents_off / 100.0,
            np.log(durs),
            np.log1p(gaps) / 5.0,
        ], axis=1).astype(np.float32)
        return {
            "feats": torch.from_numpy(feats),
            "delta": torch.from_numpy(delta),
            "shift": torch.from_numpy(shift),
            "fix": torch.from_numpy(fix),
            "inp": torch.from_numpy(inp.astype(np.float32)),
            "clean": torch.from_numpy(clean.astype(np.float32)),
            "n": n,
        }

def collate(batch):
    B = len(batch)
    T = max(b["n"] for b in batch)
    feats = torch.zeros(B, T, 4)
    delta = torch.zeros(B, T)
    shift = torch.full((B, T), -100, dtype=torch.long)  # ignore_index
    fix = torch.zeros(B, T)
    inp = torch.zeros(B, T)
    clean = torch.zeros(B, T)
    pad = torch.ones(B, T)
    for i, b in enumerate(batch):
        n = b["n"]
        feats[i, :n] = b["feats"]; delta[i, :n] = b["delta"]; shift[i, :n] = b["shift"]
        fix[i, :n] = b["fix"]; inp[i, :n] = b["inp"]; clean[i, :n] = b["clean"]; pad[i, :n] = 0.0
    return feats, delta, shift, fix, inp, clean, pad

# ---------------- model ----------------
N_SHIFT = 25  # 半音位移分类: -12..+12

class DecisionNet(nn.Module):
    def __init__(self, d=256, layers=6, heads=8, ff=1024, dropout=0.1):
        super().__init__()
        self.inp = nn.Linear(4, d)
        self.pos = nn.Parameter(self._sin_table(4096, d), requires_grad=False)
        enc = nn.TransformerEncoderLayer(d_model=d, nhead=heads, dim_feedforward=ff,
                                         dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, num_layers=layers)
        self.head_shift = nn.Linear(d, N_SHIFT)  # 半音位移分类(-12..+12)
        self.head_fix = nn.Linear(d, 1)

    @staticmethod
    def _sin_table(T, d):
        pe = torch.zeros(T, d)
        pos = torch.arange(T).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        return pe

    def forward(self, feats, pad):
        T = feats.shape[1]
        x = self.inp(feats) + self.pos[:T].unsqueeze(0)
        key_pad = pad.bool()
        h = self.encoder(x, src_key_padding_mask=key_pad)
        return self.head_shift(h), self.head_fix(h).squeeze(-1)

# ---------------- train ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus")
    ap.add_argument("out_dir")
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max-notes", type=int, default=768)
    ap.add_argument("--val-frac", type=float, default=0.02)
    ap.add_argument("--ckpt", type=str, default=None, help="resume path")
    ap.add_argument("--mask-rate", type=float, default=0.20)
    ap.add_argument("--pretrain", action="store_true", help="完形填空预训练模式(高掩码,无fix头)")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(0); np.random.seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev, "torch:", torch.__version__, flush=True)
    songs = load_corpus(args.corpus)
    print("songs:", len(songs), flush=True)
    n_val = max(8, int(len(songs) * args.val_frac))
    val_songs, train_songs = songs[:n_val], songs[n_val:]
    print("train/val:", len(train_songs), len(val_songs), flush=True)
    ds_tr = CorruptRestore(train_songs, args.max_notes, seed=1, mask_rate=args.mask_rate, pretrain=args.pretrain)
    ds_va = CorruptRestore(val_songs, args.max_notes, seed=999, mask_rate=args.mask_rate, pretrain=args.pretrain)
    dl_tr = DataLoader(ds_tr, batch_size=args.batch, shuffle=True, num_workers=4,
                       collate_fn=collate, drop_last=True, persistent_workers=True)
    dl_va = DataLoader(ds_va, batch_size=args.batch, shuffle=False, num_workers=2, collate_fn=collate)
    model = DecisionNet().to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params: {n_params/1e6:.1f}M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    ce = nn.CrossEntropyLoss(ignore_index=-100, reduction="none")
    step0 = 0
    if args.ckpt and os.path.exists(args.ckpt):
        st = torch.load(args.ckpt, map_location=dev)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        step0 = st["step"]
        print("resumed from", args.ckpt, "step", step0, flush=True)
    # 关键: 不用余弦调度器（恢复时 saved lr≈0 会让微调空转）；每步显式写 lr
    for g in opt.param_groups:
        g["lr"] = args.lr

    def evaluate(neval=24):
        model.eval()
        agg = {"n": 0, "acc": [], "fpr": [], "mae_c": [], "recall": [], "fill": []}
        with torch.no_grad():
            for bi, (feats, delta, shift, fix, inp, clean, pad) in enumerate(dl_va):
                if bi >= neval:
                    break
                sp_, fp = model(feats.to(dev), pad.to(dev))
                # 逐音符: fix 门控 × argmax 位移
                fixp = (torch.sigmoid(fp) > 0.5).float().cpu()
                sh = sp_.cpu().argmax(-1).float() - 12.0
                corr = inp + sh * fixp
                voiced = pad == 0
                is_cor = (fix == 1) & voiced
                is_ok = (fix == 0) & voiced
                err = (corr - clean).abs()
                if is_cor.any():
                    agg["acc"].append((err[is_cor] < 0.5).float().mean().item())
                    agg["mae_c"].append((err[is_cor] * 100).mean().item())
                    agg["recall"].append(fixp[is_cor].mean().item())
                if is_ok.any():
                    agg["fpr"].append((err[is_ok] > 0.5).float().mean().item())
                # 填空准确率(掩码位 argmax==真值位移索引)——预训练模式的真实指标
                tgt_idx = torch.where(fix == 1, shift, torch.full_like(shift, -100))
                pred_idx = sp_.cpu().argmax(-1)
                mfill = tgt_idx != -100
                if mfill.any():
                    agg["fill"].append((pred_idx[mfill] == tgt_idx[mfill]).float().mean().item())
                agg["n"] += 1
        model.train()
        if ds_va.pretrain:
            return {"fill_acc": round(float(np.mean(agg["fill"])), 4) if agg["fill"] else None}
        return {"acc": round(float(np.mean(agg["acc"])), 4) if agg["acc"] else None,
                "fpr": round(float(np.mean(agg["fpr"])), 4) if agg["fpr"] else None,
                "mae_cents": round(float(np.mean(agg["mae_c"])), 1) if agg["mae_c"] else None,
                "recall": round(float(np.mean(agg["recall"])), 4) if agg["recall"] else None}

    model.train()
    t0 = time.time()
    it = iter(dl_tr)
    running = []
    for step in range(step0, args.steps):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(dl_tr)
            batch = next(it)
        feats, delta, shift, fix, inp, clean, pad = [x.to(dev) for x in batch]
        sp_, fp = model(feats, pad)
        voiced = pad == 0
        # 分类损失: 对损坏音符(权1)与干净音符(权0.15,目标=位移0)都算,教模型"不动"
        tgt = torch.where(fix > 0, shift, torch.full_like(shift, 12))  # 干净音符真值位移=0(索引12)
        if ds_tr.pretrain:
            w = torch.where(fix > 0, 1.0, 0.05) * voiced.float()  # 预训练: 未掩码几乎不算
            loss_s = (ce(sp_.transpose(1, 2), tgt) * w).sum() / w.sum()
            loss_f = torch.zeros((), device=dev)
            loss = loss_s
        else:
            w = torch.where(fix > 0, 1.0, 0.15) * voiced.float()
            loss_s = (ce(sp_.transpose(1, 2), tgt) * w).sum() / w.sum()
            loss_f = (bce(fp, fix) * voiced).sum() / voiced.sum()
            loss = loss_s + 0.3 * loss_f
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        running.append([loss.item(), loss_s.item(), loss_f.item()])
        if (step + 1) % 200 == 0:
            r = np.mean(running[-200:], axis=0)
            fps = (step + 1) / (time.time() - t0)
            print(f"step {step+1} loss {r[0]:.4f} shiftCE {r[1]:.4f} fixBCE {r[2]:.4f} {fps:.2f}it/s", flush=True)
        if (step + 1) % 2000 == 0 or step + 1 == args.steps:
            m = evaluate()
            print("VAL", json.dumps(m), flush=True)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step + 1,
                        "val": m}, os.path.join(args.out_dir, "ckpt_latest.pt"))
            acc_ok = (m.get("acc") or 0) >= 0.60 and (m.get("fpr") or 1) <= 0.08
            if acc_ok:
                torch.save(model.state_dict(), os.path.join(args.out_dir, "best.pt"))
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": args.steps},
               os.path.join(args.out_dir, "ckpt_latest.pt"))
    print("TRAIN_DONE", flush=True)

if __name__ == "__main__":
    main()
