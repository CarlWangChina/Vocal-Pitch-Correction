#!/usr/bin/env python3
"""Run the trained pitchfix model on one pre-aligned pair (target=ot, reference=ts)."""
from __future__ import annotations

import os
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import yaml

ROOT = Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))
WEIGHT = ROOT / "weight_init"
sys.path.insert(0, str(WEIGHT))

from model import RvqAlignModel  # noqa: E402
from train_cur import load_ckpt  # noqa: E402
from train_pitchfix import model_config  # noqa: E402

# audio_align_ace 自带同名 model.py, 必须在 weight_init 的模型导入之后再加入路径。
sys.path.insert(0, str(ROOT / "audio_align_ace"))
from vae_fsq import SR, decode_chunked, load_vae  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work-dir", required=True)
    p.add_argument("--config", default=str(WEIGHT / "pitchfix_config.yaml"))
    p.add_argument("--ckpt", default=str(
        WEIGHT / "runs/pitchfix_kp_dtw_20261105/latest.pt"))
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--readout", choices=["hard", "soft", "proj"], default="proj")
    p.add_argument("--chunk-frames", type=int, default=0,
                   help=">0 时按该帧数分块生成(0=全量一次生成)")
    p.add_argument("--map-file", default="ts_map.npy",
                   help="对齐映射文件名(work-dir 下, 默认 ts_map.npy)")
    p.add_argument("--tag", default="", help="输出文件名后缀标记")
    args = p.parse_args()
    if not args.tag:
        args.tag = f"{args.readout}" + (f"_chunk{args.chunk_frames}"
                                        if args.chunk_frames > 0 else "")

    work = Path(args.work_dir)
    meta = json.loads((work / "pair_meta.json").read_text(encoding="utf-8"))
    stem = meta["stem"]

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    max_seq_len = int(cfg["model"]["max_seq_len"])
    device = f"cuda:{args.gpu}"

    # Roles: the out-of-tune target is ot; the aligned reference is ts.
    # feat_ts 必须按本次使用的映射从原始参考特征重新扭曲(aligned_reference_feature.npy
    # 是按旧 ts_map 扭曲的, 换映射后不能再用)。
    feat_ot = np.load(work / "target_feature.npy").astype(np.float32)
    feat_ref_raw = np.load(work / "reference_feature.npy").astype(np.float32)
    ts_map_full = np.load(work / args.map_file).astype(np.int64)
    codes_ref = np.load(work / "reference_codes.npy").astype(np.int64)
    codes_ot_np = np.load(work / "target_codes.npy").astype(np.int64)

    # codes files are stored as (Q, T) by the RVQ encoder CLI.
    if codes_ref.ndim == 2:
        codes_ref = codes_ref.T
    if codes_ot_np.ndim == 2:
        codes_ot_np = codes_ot_np.T
    T = min(len(ts_map_full), len(feat_ot), len(codes_ot_np))
    if T > max_seq_len:
        raise ValueError(f"T={T} exceeds max_seq_len={max_seq_len}")
    map_idx = np.clip(ts_map_full[:T], 0, len(feat_ref_raw) - 1)
    feat_ts = feat_ref_raw[map_idx]

    feat_ts_t = torch.from_numpy(feat_ts[:T]).unsqueeze(0).to(device)
    feat_ot_t = torch.from_numpy(feat_ot[:T]).unsqueeze(0).to(device)
    codes_ts_t = torch.from_numpy(codes_ref[map_idx]).unsqueeze(0).long().to(device)
    codes_ot_t = torch.from_numpy(codes_ot_np[:T]).unsqueeze(0).long().to(device)

    model = RvqAlignModel(model_config(cfg["model"])).to(device)
    load_ckpt(args.ckpt, model, None, None, warm=False)
    model.eval()

    vae = load_vae(device=device, dtype="float32")
    hop = SR // int(cfg["data"]["model_rate"])  # 每帧采样点数 (48k/25=1920)

    def run_generate(t0, t1):
        with torch.no_grad():
            return model.generate(
                feat_ts_t[:, t0:t1], feat_ot_t[:, t0:t1],
                codes_ts_t[:, t0:t1], codes_ot_t[:, t0:t1],
                readout=args.readout)

    def decode_wav(latent_2d):
        w = decode_chunked(latent_2d.float(), vae, dtype=torch.float32)
        return w  # (2, samples)

    chunk = int(args.chunk_frames)
    if chunk > 0:
        # 8 秒分块, 与训练分布一致; 块间波形交叉淡化, 淡化区 0.4 s。
        fade_s = int(0.4 * SR)
        wav_full = None
        lat_parts, codes_parts, f0_parts = [], [], []
        starts = list(range(0, T, chunk))
        for ci, t0 in enumerate(starts):
            t1 = min(t0 + chunk, T)
            codes_c, f0_c, latent_c = run_generate(t0, t1)
            w = decode_wav(latent_c[0])  # (2, n)
            n_s = w.shape[1]
            if wav_full is None:
                wav_full = w
            else:
                f = min(fade_s, n_s // 2, wav_full.shape[1])
                if f > 0:
                    ramp = torch.linspace(0.0, 1.0, f, device=w.device)
                    wav_full[:, -f:] *= (1.0 - ramp)
                    w = w.clone()
                    w[:, :f] *= ramp
                wav_full = torch.cat([wav_full, w], dim=1)
            lat_parts.append(latent_c[0].float().cpu().numpy())
            codes_parts.append(codes_c[0].cpu().numpy())
            f0_parts.append(f0_c[0].cpu().numpy())
        lat = np.concatenate(lat_parts).astype(np.float32)
        codes_np = np.concatenate(codes_parts)
        f0_np = np.concatenate(f0_parts)
        wav = wav_full
    else:
        with torch.no_grad():
            codes, f0_bins, latent = run_generate(0, T)
        lat = latent[0].float().cpu().numpy().astype(np.float32)
        codes_np = codes[0].cpu().numpy()
        f0_np = f0_bins[0].cpu().numpy()
        wav = decode_wav(latent[0])
    del vae
    torch.cuda.empty_cache()

    out_wav = work / f"{stem}_corrected_{args.tag}.wav"
    np.save(work / f"{stem}_lat.npy", lat)
    np.save(work / f"{stem}_codes.npy", codes_np.astype(np.int16))
    np.save(work / f"{stem}_f0_bins.npy", f0_np.astype(np.int64))
    sf.write(str(out_wav), wav.T.numpy(), SR)

    metrics = dict(meta)
    metrics.update({
        "checkpoint": str(args.ckpt),
        "config": str(args.config),
        "frames": int(T),
        "seconds": T / float(cfg["data"]["model_rate"]),
        "readout": args.readout,
        "generated_voiced_fraction": float((f0_np > 0).mean()),
        "chunk_frames": int(args.chunk_frames),
        "tag": args.tag,
        "latent_shape": list(lat.shape),
        "wav_shape": list(wav.shape),
        "wav_finite": bool(np.isfinite(wav.numpy()).all()),
        "corrected_wav": str(out_wav),
    })
    (work / f"metrics_{args.tag}.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"ok": True, "stem": stem, "tag": args.tag,
                      "frames": int(T),
                      "wav_finite": metrics["wav_finite"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
