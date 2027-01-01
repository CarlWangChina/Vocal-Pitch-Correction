#!/usr/bin/env python3
"""用 GatedAlignment 对一对音频跑完整修音 + 谈话去除(推理)。

与 gate_demo 的区别: 不插 TTS, 目标音频本身可能含用户谈话,
门控自动检测并静音这些区域(帧在 ts_map 中置 -1 且输出波形静音)。

产物(--out 子目录, 默认 <work>/gated_run):
  ts_map_gated.npy     门控后的修音映射(关闭/未覆盖帧 = -1)
  <stem>_samoye_refined.wav  纯 samoye 修音结果(未静音, 对照)
  <stem>_gated_corrected.wav 修音 + 谈话段静音(最终输出)
  gate_prob.npy / gated_stats.json
"""
from __future__ import annotations

import os
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))
WEIGHT = ROOT / "weight_init"
sys.path.insert(0, str(WEIGHT))
from gated_align import load_gated, FEAT  # noqa: E402

SR = 32000


def closed_segments(mask: np.ndarray, min_len: int = 15, fps: int = 25):
    """连续关闭段(>=min_len 帧)的起止秒."""
    segs = []
    s = None
    for i, v in enumerate(~mask):
        if v and s is None:
            s = i
        elif not v and s is not None:
            if i - s >= min_len:
                segs.append([round(s / fps, 2), round(i / fps, 2)])
            s = None
    if s is not None and len(mask) - s >= min_len:
        segs.append([round(s / fps, 2), round(len(mask) / fps, 2)])
    return segs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work-dir", required=True,
                   help="pair 目录(含 target_feature/reference_feature/"
                        "ts_map_refined/pair_meta/target_input/reference_input)")
    p.add_argument("--out", default=None, help="输出子目录名(默认 gated_run)")
    p.add_argument("--aligner-ckpt", default=str(
        ROOT / "models/f0_align_e2e/final.pt"))
    p.add_argument("--gate-ckpt", default=str(
        ROOT / "models/cost_gate2/best.pt"))
    p.add_argument("--gpu", type=int, default=2)
    args = p.parse_args()
    torch.cuda.set_device(args.gpu)
    work = Path(args.work_dir)
    stem = json.loads((work / "pair_meta.json").read_text())["stem"]
    outdir = work / (args.out or "gated_run")
    outdir.mkdir(exist_ok=True)

    feat_tgt = np.load(work / "target_feature.npy")
    feat_ref = np.load(work / "reference_feature.npy")
    tsm = np.load(work / "ts_map_refined.npy").astype(np.int64)
    T = feat_tgt.shape[0]
    path = tsm[:T].copy()
    if T > len(tsm):
        path = np.concatenate([path, np.arange(len(tsm), T)])
    valid_map = np.zeros(T, dtype=bool)
    valid_map[:min(len(tsm), T)] = True

    model = load_gated(args.aligner_ckpt, args.gate_ckpt, args.gpu)
    with torch.no_grad():
        r = model(feat_tgt, feat_ref, path=path, differentiable=False)
    g = r["gate_prob"].cpu().numpy()
    mask = r["mask"].cpu().numpy()
    cov = r["cov"].cpu().numpy()
    c_min = r["c_min"].cpu().numpy()
    np.save(outdir / "gate_prob.npy", g.astype(np.float32))

    # 门控后的 ts_map: 关闭帧或无覆盖帧 -> -1
    keep = mask & valid_map & cov
    tsm_out = path.copy().astype(np.int32)
    tsm_out[~keep] = -1
    np.save(outdir / "ts_map_gated.npy", tsm_out)

    # samoye 修音(原 pair 的输入直接复用)
    for f in ("target_input.wav", "reference_input.wav", "pair_meta.json"):
        if not (outdir / f).exists():
            shutil.copy(work / f, outdir / f)
    r_ = subprocess.run(
        ["/home/xiaoyu/anaconda3/envs/diffpitcher/bin/python", "-u",
         str(WEIGHT / "samoye_resynth_refined.py"),
         "--work-dir", str(outdir), "--map-file", "ts_map_gated.npy",
         "--gpu", str(args.gpu)], capture_output=True, text=True)
    (outdir / "samoye.log").write_text(r_.stdout + r_.stderr)
    synth_path = outdir / f"{stem}_samoye_refined.wav"
    if not synth_path.exists():
        print(r_.stderr[-2000:])
        raise SystemExit("samoye resynth failed")

    # 输出波形: 关闭帧静音(25Hz 掩码插值到波形采样率)
    wav, sr_wav = sf.read(synth_path)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    k = np.hanning(25)
    k /= k.sum()
    env = np.interp(np.arange(len(wav)) / sr_wav,
                    np.arange(len(mask)) / 25.0,
                    np.convolve(mask.astype(np.float32), k, mode="same"),
                    left=1.0, right=1.0)
    gated = (wav * env).astype(np.float32)
    sf.write(outdir / f"{stem}_gated_corrected.wav", gated, sr_wav)

    stats = {
        "stem": stem,
        "frames25": int(T),
        "cov_frac": float(cov.mean()),
        "gate_open_frac": float(mask.mean()),
        "mean_cmin_open": float(np.nanmean(c_min[mask & cov])),
        "mean_cmin_closed": float(np.nanmean(c_min[~mask & cov])),
        "closed_segments_sec": closed_segments(mask),
        "n_closed_segments": len(closed_segments(mask)),
        "gated_output": str(outdir / f"{stem}_gated_corrected.wav"),
    }
    (outdir / "gated_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
