#!/usr/bin/env python3
"""Build the gate training dataset v2: per-frame [f0, pd, c_min] + labels.

v1 (cost-only) 在真实歌曲上失败: 跑调唱歌与参考的声学匹配本身很差,
与 TTS 语音的代价分布重叠甚至倒挂。v2 把 crepe 的 f0(log1p) 和
周期性 pd 作为主导通道(唱歌=稳定浊音, 语音=浊音度低且抖动),
c_min(带内最小 soft-DTW 代价)作为辅助通道。

样本构造与 v1 相同(pos/neg/mixed, 标签来自构造)。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))
WEIGHT = ROOT / "weight_init"
sys.path.insert(0, str(WEIGHT))

from dataset import NpzReader, build_feature, load_ids  # noqa: E402
from frame_cost import load_aligner, frame_cost  # noqa: E402

CACHE = WEIGHT / "pitchfix_data/cache"
PPG_DIM, VEC_DIM = 1280, 256
FEAT = PPG_DIM + VEC_DIM
F0_COL, PD_COL = FEAT, FEAT + 1  # build_feature: [ppg, vec, f0, pd, mel]


def load_route_feat(sid, route):
    with NpzReader(CACHE / route / f"{sid}.npz") as z:
        d = z.asdict()
    T = int(d["rvq_codes"].shape[1])
    return build_feature(d, T)  # (T, 1638) full


def sample_windows(rng, T, l1_range=(50, 80), tts_range=(35, 60),
                   l2_range=(50, 80)):
    l1 = int(rng.integers(*l1_range))
    l_tts = int(rng.integers(*tts_range))
    l2 = int(rng.integers(*l2_range))
    need = l1 + l_tts + l2
    if T < need + 10:
        return None
    a = int(rng.integers(0, T - need))
    return a, l1, l_tts, l2


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ids", default=str(WEIGHT / "pitchfix_data/ids.txt"))
    p.add_argument("--ref-route", default="timeshift")
    p.add_argument("--tts-feat-dir", required=True)
    p.add_argument("--ckpt", default=str(
        ROOT / "models/f0_align_e2e/final.pt"))
    p.add_argument("--gpu", type=int, default=2)
    p.add_argument("--n-train", type=int, default=1500)
    p.add_argument("--n-val", type=int, default=300)
    p.add_argument("--windows-per-id", type=int, default=2)
    p.add_argument("--max-shift", type=int, default=50)
    p.add_argument("--seed", type=int, default=20261106)
    p.add_argument("--out", default=str(WEIGHT / "pitchfix_data/gate_ds4"))
    args = p.parse_args()
    torch.cuda.set_device(args.gpu)
    rng = np.random.default_rng(args.seed)
    train_ids, _ = load_ids(args.ids, 0.0, args.seed)
    base = list(train_ids)
    sel = [base[int(rng.integers(0, len(base)))]
           for _ in range(args.n_train + args.n_val)]

    tts_dir = Path(args.tts_feat_dir)
    tts_feats = [np.load(f) for f in sorted(tts_dir.glob("*.npy"))]
    print(f"ids={len(sel)} tts_feats={len(tts_feats)}", flush=True)
    model = load_aligner(args.ckpt, args.gpu)

    def shifted(feat, shift):
        """同内容按 shift 帧平移的伪参考（正值=参考滞后）。"""
        if shift == 0:
            return feat.copy()
        out = np.empty_like(feat)
        if shift > 0:
            out[:shift] = feat[0]
            out[shift:] = feat[:-shift]
        else:
            out[shift:] = feat[-1]
            out[:shift] = feat[-shift:]
        return out

    def channels(feat_seg, feat_ref):
        """feat_seg (t,D) vs feat_ref (n,D) -> (t,3) [f0, pd, c_min]."""
        cmin = frame_cost(model, feat_seg[:, :FEAT], feat_ref[:, :FEAT],
                          args.gpu, want_min=True)[1]
        return np.stack([feat_seg[:, F0_COL], feat_seg[:, PD_COL], cmin],
                        axis=1).astype(np.float32)

    chans, labels, kinds = [], [], []
    for k, sid in enumerate(sel):
        try:
            fot = load_route_feat(sid, "outtune")
        except Exception as e:
            print(f"skip {sid}: {repr(e)[:120]}", flush=True)
            continue
        T = len(fot)
        for _ in range(args.windows_per_id):
            w = sample_windows(rng, T)
            if w is None:
                continue
            a, l1, l_tts, l2 = w
            tf = tts_feats[int(rng.integers(0, len(tts_feats)))]
            if len(tf) < l_tts:
                tf = np.pad(tf, ((0, l_tts - len(tf)), (0, 0)), mode="edge")
            t0 = int(rng.integers(0, len(tf) - l_tts))
            tts = tf[t0:t0 + l_tts]
            sh = int(rng.integers(-args.max_shift, args.max_shift + 1))
            ref = shifted(fot, sh)

            # pos: 唱歌 vs 同内容平移参考（带内可对齐）
            chans.append(channels(fot[a:a + l1], ref[a:a + l1]))
            labels.append(np.ones(l1, dtype=np.int8))
            kinds.append("pos")
            # neg: TTS vs 唱歌参考
            seg = int(rng.integers(0, max(1, T - l_tts)))
            chans.append(channels(tts, ref[seg:seg + l_tts]))
            labels.append(np.zeros(l_tts, dtype=np.int8))
            kinds.append("neg")
            # mixed: [唱歌 | TTS | 唱歌] vs 对应平移参考
            mix_t = np.concatenate(
                [fot[a:a + l1], tts, fot[a + l1:a + l1 + l2]], axis=0)
            chans.append(channels(mix_t, ref[a:a + l1 + l2]))
            labels.append(np.concatenate(
                [np.ones(l1, dtype=np.int8), np.zeros(l_tts, dtype=np.int8),
                 np.ones(l2, dtype=np.int8)]))
            kinds.append("mixed")
        if (k + 1) % 50 == 0:
            print(f"{k + 1}/{len(sel)} ids done, samples={len(chans)}",
                  flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    offset = np.concatenate([[0], np.cumsum([len(c) for c in chans])[:-1]])
    np.savez_compressed(
        out / "gate_ds.npz",
        ch=np.concatenate(chans).astype(np.float32),
        label=np.concatenate(labels),
        offset=offset.astype(np.int64),
        kind=np.array(kinds),
        ids=np.array(sel),
    )
    meta = {"samples": len(chans), "frames": int(offset[-1] + len(chans[-1])),
            "split": {"train": args.n_train, "val": args.n_val},
            "ckpt": args.ckpt,
            "channels": ["f0_log1p", "pd", "c_min"]}
    (out / "gate_ds_meta.json").write_text(json.dumps(meta, indent=2))
    print("DONE " + json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
