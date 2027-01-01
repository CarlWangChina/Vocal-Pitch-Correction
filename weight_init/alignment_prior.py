#!/usr/bin/env python3
"""Cached keypoint + Hard-DTW priors for pitch-correction training.

The already verified NeuralAlignmentPipeline supplies both the keypoint model and
its identity-initialized Whisper DTW projection. Keypoint global alignment is
computed on the original outtune/timeshift waveforms and cached 100 Hz F0. DTW is
then computed on cached 25 Hz Whisper features. The result maps each outtune/ori
frame to a source frame in the original (still 2 s-padded) timeshift cache.

This is a discrete preprocessing prior, not an end-to-end differentiable warp.
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Avoid CPU oversubscription before importing torch.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from neural_pipeline import NeuralAlignmentPipeline  # noqa: E402

ROOT = Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))
PROD_PREPROCESS = ROOT / "script/data_preprocess/audio_align"
DEFAULT_CKPT = ROOT / "weight_init/initial_alignment_pipeline_whisper.pt"
_PIPELINE = None
_DECODE = None


def load_alignment_pipeline(path=DEFAULT_CKPT, cached_frame_rate=25.0):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = NeuralAlignmentPipeline(**payload["config"])
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    # The verified model used 50 Hz features. Cached ext features are 25 Hz;
    # retain the exact projection weights but use the correct DTW band units.
    model.dtw.frame_hop_sec.fill_(1.0 / float(cached_frame_rate))
    return model, payload


def shifted_reference_indices(n_target, shift_frames, n_reference):
    """Reference indices on the original target timeline.

    keypoint.global_shift_sec means outtune + shift matches timeshift. Therefore
    target frame t reads timeshift frame t + shift. Clipping only affects edges.
    """
    idx = np.arange(int(n_target), dtype=np.int64) + int(shift_frames)
    return np.clip(idx, 0, max(0, int(n_reference) - 1)).astype(np.int32)


def _init_worker(checkpoint):
    global _PIPELINE, _DECODE
    torch.set_num_threads(1)
    _PIPELINE, _ = load_alignment_pipeline(checkpoint)
    import sys
    sys.path.insert(0, str(PROD_PREPROCESS))
    from preprocess_align import decode_audio
    _DECODE = decode_audio


def align_one(sid, cache_dir, out_dir):
    cache_dir = Path(cache_dir)
    out_dir = Path(out_dir)
    out = out_dir / f"{sid}.npz"
    if out.exists():
        with np.load(out, allow_pickle=False) as z:
            return {"id": sid, "skipped": True,
                    "keypoint_shift_sec": float(z["keypoint_shift_sec"]),
                    "dtw_avg_cost": float(z["dtw_avg_cost"]),
                    "identity_avg_cost": float(z["identity_avg_cost"])}

    with np.load(cache_dir / "outtune" / f"{sid}.npz", allow_pickle=False) as z:
        ot_ppg = z["ppg"].astype(np.float32)
        ot_f0 = z["f0"].astype(np.float32)
        ot_src = json.loads(str(z["meta"]))["src"]
        ot_codes = z["rvq_codes"].shape[1]
    with np.load(cache_dir / "timeshift" / f"{sid}.npz", allow_pickle=False) as z:
        ts_ppg = z["ppg"].astype(np.float32)
        ts_f0 = z["f0"].astype(np.float32)
        ts_src = json.loads(str(z["meta"]))["src"]

    # Keypoint stage: use the original model and its initial residual weights.
    ot_wav = _DECODE(ot_src, int(_PIPELINE.keypoint.sample_rate))
    ts_wav = _DECODE(ts_src, int(_PIPELINE.keypoint.sample_rate))
    kp = _PIPELINE.keypoint(ot_wav, ts_wav, ot_f0, ts_f0, use_residual=True)
    shift_sec = float(kp["global_shift_sec"])
    shift_frames = int(round(shift_sec * 25.0))

    n = min(int(ot_codes), len(ot_ppg))
    if n <= 1 or len(ts_ppg) <= 1:
        raise ValueError(f"insufficient frames for {sid}: ot={n}, ts={len(ts_ppg)}")
    base_idx = shifted_reference_indices(n, shift_frames, len(ts_ppg))
    ref = torch.from_numpy(ts_ppg[base_idx])
    ori = torch.from_numpy(ot_ppg[:n])

    # DTW stage: exact initial projection + original librosa Hard-DTW solver.
    cost = _PIPELINE.dtw.cost_matrix(ori, ref)
    mapping, avg_cost, _ = _PIPELINE.dtw.hard_dtw(cost)
    ts_map = np.asarray(mapping, dtype=np.int64) + int(shift_frames)
    in_bounds = (ts_map >= 0) & (ts_map < len(ts_ppg))
    ts_map = np.clip(ts_map, 0, len(ts_ppg) - 1).astype(np.int32)
    identity_avg_cost = float(torch.diagonal(cost).mean())

    tmp = out.with_suffix(".npz.tmp")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(tmp, "wb") as f:
        np.savez(
            f,
            ts_map=ts_map,
            map_in_bounds=in_bounds,
            keypoint_shift_sec=np.asarray(shift_sec, dtype=np.float32),
            keypoint_shift_frames=np.asarray(shift_frames, dtype=np.int32),
            dtw_avg_cost=np.asarray(avg_cost, dtype=np.float32),
            identity_avg_cost=np.asarray(identity_avg_cost, dtype=np.float32),
            frame_rate=np.asarray(25.0, dtype=np.float32),
            keypoint_global_residual_sec=np.asarray(
                kp["global_residual_sec"], dtype=np.float32),
            keypoint_segment_count=np.asarray(len(kp["plans"]), dtype=np.int32),
        )
    os.replace(tmp, out)
    return {"id": sid, "skipped": False, "keypoint_shift_sec": shift_sec,
            "keypoint_shift_frames": shift_frames, "dtw_avg_cost": avg_cost,
            "identity_avg_cost": identity_avg_cost,
            "map_in_bounds": float(in_bounds.mean())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache-dir", default=str(ROOT / "weight_init/pitchfix_data/cache"))
    p.add_argument("--id-list", default=str(ROOT / "weight_init/pitchfix_data/ids.txt"))
    p.add_argument("--out-dir", default=str(ROOT / "weight_init/pitchfix_data/alignment"))
    p.add_argument("--checkpoint", default=str(DEFAULT_CKPT))
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--summary", default=None)
    args = p.parse_args()

    ids = [x.strip() for x in open(args.id_list, encoding="utf-8") if x.strip()]
    if args.limit is not None:
        ids = ids[: args.limit]
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    if args.workers <= 1:
        _init_worker(args.checkpoint)
        results = [align_one(sid, args.cache_dir, args.out_dir) for sid in ids]
    else:
        with ProcessPoolExecutor(max_workers=args.workers,
                                 initializer=_init_worker,
                                 initargs=(args.checkpoint,)) as pool:
            futures = [pool.submit(align_one, sid, args.cache_dir, args.out_dir)
                       for sid in ids]
            results = []
            for k, fut in enumerate(futures, 1):
                results.append(fut.result())
                if k % 100 == 0 or k == len(futures):
                    print(f"aligned {k}/{len(futures)}", flush=True)

    fresh = [r for r in results if not r.get("skipped")]
    summary = {
        "count": len(results),
        "computed": len(fresh),
        "skipped": len(results) - len(fresh),
        "mean_keypoint_shift_sec": float(np.mean(
            [r["keypoint_shift_sec"] for r in results])),
        "mean_dtw_cost": float(np.mean([r["dtw_avg_cost"] for r in results])),
        "mean_identity_cost_after_keypoint": float(np.mean(
            [r["identity_avg_cost"] for r in results])),
        "dtw_cost_not_worse_fraction": float(np.mean(
            [r["dtw_avg_cost"] <= r["identity_avg_cost"] + 1e-6 for r in results])),
        "checkpoint": str(args.checkpoint),
        "feature": "Whisper PPG at 25 Hz",
        "method": "keypoint global shift + hard DTW; discrete cached prior",
    }
    text = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    summary_path = Path(args.summary) if args.summary else \
        Path(args.out_dir).parent / "alignment_summary.json"
    summary_path.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
