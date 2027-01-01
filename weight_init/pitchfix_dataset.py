#!/usr/bin/env python3
"""Outtune + keypoint/DTW-aligned timeshift -> original RVQ/F0 dataset."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from dataset import (NpzReader, _feat_window, _f0_window, build_feature,
                     collate, f0_to_bins, load_ids)


class PitchFixDataset(Dataset):
    """Return windows on the outtune/original timeline at 25 Hz.

    ts_map[t] is produced by alignment_prior.py and indexes the original,
    2-second-padded timeshift arrays. Both continuous features and RVQ codes are
    warped with exactly the same map. Padding is masked against original targets.
    """

    def __init__(self, ids, cache_dir, alignment_dir, chunk_frames,
                 is_train=True, seed=0):
        self.ids = list(ids)
        self.cache_dir = Path(cache_dir)
        self.alignment_dir = Path(alignment_dir)
        self.chunk_frames = int(chunk_frames)
        self.is_train = bool(is_train)
        self.seed = int(seed)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        sid = self.ids[idx]
        C = self.chunk_frames
        with np.load(self.alignment_dir / f"{sid}.npz", allow_pickle=False) as z:
            ts_map = z["ts_map"].astype(np.int64)
        with NpzReader(self.cache_dir / "timeshift" / f"{sid}.npz") as zts, \
                NpzReader(self.cache_dir / "outtune" / f"{sid}.npz") as zot, \
                NpzReader(self.cache_dir / "ori" / f"{sid}.npz") as zori:
            for z, name in ((zts, "timeshift"), (zot, "outtune"), (zori, "ori")):
                if not z.has("rvq_codes"):
                    raise RuntimeError(f"missing rvq_codes: {sid}/{name}")
            codes_ts_all = np.asarray(zts.read("rvq_codes")).T.astype(np.int64)
            codes_ot_all = np.asarray(zot.read("rvq_codes")).T.astype(np.int64)
            codes_ori_all = np.asarray(zori.read("rvq_codes")).T.astype(np.int64)
            T = min(len(codes_ot_all), len(codes_ori_all), len(ts_map))
            T_ts = len(codes_ts_all)
            if T <= 0 or T_ts <= 0:
                raise RuntimeError(f"empty sequence: {sid}, T={T}, T_ts={T_ts}")

            ts_fused = zts.shape("ppg")[0] < 2 * T_ts
            ot_fused = zot.shape("ppg")[0] < 2 * len(codes_ot_all)
            ts_mel_fused = zts.shape("mel")[0] < 4 * T_ts
            ot_mel_fused = zot.shape("mel")[0] < 4 * len(codes_ot_all)

            if T >= C:
                start = int(torch.randint(0, T - C + 1, (1,)).item()) if self.is_train \
                    else (self.seed + idx) % (T - C + 1)
                L = C
            else:
                start, L = 0, T
            end = start + L

            feat_ot = _feat_window(zot, start, L, ot_fused, ot_mel_fused)
            f0_bins = _f0_window(zori, start, L)
            codes_ot = codes_ot_all[start:end]
            codes_ori = codes_ori_all[start:end]

            source_idx = np.clip(ts_map[start:end], 0, T_ts - 1)
            if T < C:
                # Short clips dominate this corpus; reading them once is cheaper
                # than many small seeks and keeps the padding semantics explicit.
                ts_all = build_feature(zts.asdict(), T_ts)
                feat_ts = ts_all[source_idx]
            else:
                # DTW maps are monotone, so a bounding read covers the window.
                lo = int(source_idx.min())
                hi = int(source_idx.max()) + 1
                ts_window = _feat_window(zts, lo, hi - lo,
                                         ts_fused, ts_mel_fused)
                feat_ts = ts_window[source_idx - lo]
            codes_ts = codes_ts_all[source_idx]

        def pad(a):
            out = np.zeros((C,) + a.shape[1:], dtype=a.dtype)
            out[:L] = a
            return out

        mask = np.zeros(C, dtype=bool)
        mask[L:] = True
        return {
            "feat_ts": torch.from_numpy(pad(feat_ts)),
            "feat_ot": torch.from_numpy(pad(feat_ot)),
            "codes_ts": torch.from_numpy(pad(codes_ts)),
            "codes_ot": torch.from_numpy(pad(codes_ot)),
            "codes_ori": torch.from_numpy(pad(codes_ori)),
            "f0_bins_ori": torch.from_numpy(pad(f0_bins)),
            "mask": torch.from_numpy(mask),
            "valid_frames": torch.tensor(L, dtype=torch.long),
        }


__all__ = ["PitchFixDataset", "collate", "load_ids", "f0_to_bins"]
