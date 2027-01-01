#!/usr/bin/env python3
"""Prepare and run one arbitrary outtune/reference pair through the pitchfix model."""
from __future__ import annotations

import os
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))
WEIGHT = ROOT / "weight_init"
PY = "/home/xiaoyu/anaconda3/envs/diffpitcher/bin/python"
AUDIO_EDIT = Path(PY)
ACESTEP = Path(PY)

# Production helper paths.
sys.path.insert(0, str(ROOT / "audio_align_ace"))
sys.path.insert(0, str(ROOT / "script/data_preprocess/audio_align"))
import test_align_common as common  # noqa: E402
from preprocess_align import decode_audio  # noqa: E402
from samoye_feats import SamoyeExtractor  # noqa: E402

# Local experiment modules live beside this script.
sys.path.insert(0, str(WEIGHT))
from alignment_prior import (DEFAULT_CKPT, load_alignment_pipeline,  # noqa: E402
                             shifted_reference_indices)
from dataset import build_feature  # noqa: E402


def build_model_feature(extractor, wav16):
    ppg = extractor.ppg(wav16)
    vec = extractor.vec(wav16)
    f0, pd = extractor.f0(wav16)
    mel = common.log_mel_np(wav16)
    n = min(len(ppg) // 2, len(vec) // 2, len(f0) // 4, len(pd) // 4,
            mel.shape[0] // 4)
    if n <= 0:
        raise ValueError("audio is too short for 25 Hz features")
    raw = {"ppg": ppg, "vec": vec, "f0": f0, "pd": pd, "mel": mel}
    feat = build_feature(raw, n).astype(np.float32)
    meta = {"ppg_frames": len(ppg), "vec_frames": len(vec),
            "f0_frames": len(f0), "mel_frames": mel.shape[0],
            "model25_frames": n}
    return feat, meta, np.asarray(f0, dtype=np.float32), np.asarray(pd)


def save_trimmed_wav(src, dst, trim_s, max_seconds):
    wav = common.decode48_stereo(src)
    off = int(trim_s * common.SR48)
    if max_seconds > 0:
        wav = wav[:, off:off + int(max_seconds * common.SR48)]
    elif off:
        wav = wav[:, off:]
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst), wav.T.numpy(), common.SR48)


def encode_rvq_cli(src, out_prefix, trim_s, max_seconds, gpu):
    cmd = [str(ACESTEP), "-u", str(ROOT / "audio_align_ace_rvq/rvq_encode_cli.py"),
           "--audio", str(src), "--out-lat", f"{out_prefix}_lat.npy",
           "--out-codes", f"{out_prefix}_codes.npy",
           "--start-sec", f"{trim_s:.6f}", "--max-seconds", f"{max_seconds:.6f}",
           "--gpu", str(gpu)]
    subprocess.run(cmd, check=True)
    codes = np.load(f"{out_prefix}_codes.npy")
    return codes.shape[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--target", required=True, help="长文件名、带时间戳、被修音音频")
    p.add_argument("--reference", required=True, help="短文件名参考音频")
    p.add_argument("--work-dir", required=True)
    p.add_argument("--config", default=str(WEIGHT / "pitchfix_config.yaml"))
    p.add_argument("--ckpt", default=str(
        WEIGHT / "runs/pitchfix_kp_dtw_20261105/latest.pt"))
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--max-seconds", type=float, default=0.0, help="0=全量")
    p.add_argument("--silence-thr", type=float, default=1e-3)
    args = p.parse_args()
    torch.cuda.set_device(args.gpu)

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    target, reference = Path(args.target), Path(args.reference)
    stem = target.stem

    target16 = common.decode16(target)
    reference16 = common.decode16(reference)
    trim_s = common.leading_silence_seconds(target16, reference16, common.SR16,
                                            args.silence_thr)
    off16 = int(trim_s * common.SR16)
    max16 = int(args.max_seconds * common.SR16) if args.max_seconds > 0 else None
    end16 = None if max16 is None else off16 + max16
    target16 = target16[off16:end16]
    reference16 = reference16[off16:end16]
    if len(target16) < common.SR16 or len(reference16) < common.SR16:
        raise ValueError(f"trimmed audio too short: target={len(target16)}, "
                         f"reference={len(reference16)}")

    extractor = SamoyeExtractor(ROOT / "samoye", device=f"cuda:{args.gpu}",
                                need=("ppg", "vec", "f0"))
    target_feat, target_shape, target_f0, _ = build_model_feature(extractor, target16)
    reference_feat, reference_shape, reference_f0, _ = build_model_feature(
        extractor, reference16)
    del extractor
    torch.cuda.empty_cache()

    # Original-waveform keypoint stage.
    target48 = decode_audio(target, common.SR48)[int(trim_s * common.SR48):]
    reference48 = decode_audio(reference, common.SR48)[int(trim_s * common.SR48):]
    if args.max_seconds > 0:
        target48 = target48[:int(args.max_seconds * common.SR48)]
        reference48 = reference48[:int(args.max_seconds * common.SR48)]
    pipeline, alignment_payload = load_alignment_pipeline(DEFAULT_CKPT)
    keypoint = pipeline.keypoint(target48, reference48, target_f0, reference_f0,
                                 use_residual=True)
    shift_sec = float(keypoint["global_shift_sec"])
    shift_frames = int(round(shift_sec * 25.0))

    # Cache-grid Hard-DTW stage using the model's exact initial projection.
    n = min(len(target_feat), len(reference_feat))
    base_idx = shifted_reference_indices(n, shift_frames, len(reference_feat))
    cost = pipeline.dtw.cost_matrix(
        torch.from_numpy(target_feat[:n, :1280]),
        torch.from_numpy(reference_feat[base_idx, :1280]))
    mapping, dtw_cost, _ = pipeline.dtw.hard_dtw(cost)
    ts_map = np.clip(np.asarray(mapping, dtype=np.int64) + shift_frames,
                     0, len(reference_feat) - 1).astype(np.int32)
    identity_cost = float(torch.diagonal(cost).mean())
    aligned_reference = reference_feat[ts_map]

    np.save(work / "target_feature.npy", target_feat)
    np.save(work / "reference_feature.npy", reference_feat)
    np.save(work / "aligned_reference_feature.npy", aligned_reference)
    np.save(work / "ts_map.npy", ts_map)
    save_trimmed_wav(target, work / "target_input.wav", trim_s, args.max_seconds)
    save_trimmed_wav(reference, work / "reference_input.wav", trim_s, args.max_seconds)

    t_codes = encode_rvq_cli(target, work / "target", trim_s,
                             args.max_seconds, args.gpu)
    r_codes = encode_rvq_cli(reference, work / "reference", trim_s,
                             args.max_seconds, args.gpu)

    meta = {
        "target": str(target), "reference": str(reference), "stem": stem,
        "work_dir": str(work), "checkpoint": args.ckpt, "gpu": args.gpu,
        "trim_seconds": trim_s,
        "max_seconds": args.max_seconds,
        "target_shape": target_shape, "reference_shape": reference_shape,
        "model_frames": len(target_feat), "target_rvq_frames": t_codes,
        "reference_rvq_frames": r_codes,
        "keypoint_shift_sec": shift_sec,
        "keypoint_shift_frames": shift_frames,
        "keypoint_global_residual_sec": float(keypoint["global_residual_sec"]),
        "keypoint_segment_count": len(keypoint["plans"]),
        "dtw_avg_cost": float(dtw_cost),
        "identity_avg_cost_after_keypoint": identity_cost,
        "alignment_checkpoint": str(DEFAULT_CKPT),
        "alignment_tensors": len(alignment_payload["model_state_dict"]),
    }
    (work / "pair_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    infer_cmd = [str(ACESTEP), "-u", str(WEIGHT / "infer_generic_pair.py"),
                 "--work-dir", str(work), "--config", args.config,
                 "--ckpt", args.ckpt, "--gpu", str(args.gpu),
                 "--readout", "proj"]
    t0 = time.time()
    subprocess.run(infer_cmd, check=True)
    meta["infer_seconds"] = time.time() - t0
    (work / "pair_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"ok": True, "work_dir": str(work),
                      "frames": min(len(target_feat), t_codes),
                      "gpu": args.gpu}, ensure_ascii=False))


if __name__ == "__main__":
    main()
