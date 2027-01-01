#!/usr/bin/env python3
"""Generate corrected RVQ audio from one outtune/timeshift/original triple."""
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

from model import RvqAlignModel
from pitchfix_dataset import PitchFixDataset
from train_cur import load_ckpt
from train_pitchfix import model_config

ROOT = Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))
sys.path.insert(0, str(ROOT / "audio_align_ace"))
from vae_fsq import (SR, decode_audio_stereo, decode_chunked, load_vae)  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--id", default=None)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--gpu", type=int, default=2)
    p.add_argument("--readout", choices=["hard", "soft", "proj"], default="proj")
    args = p.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    dc = cfg["data"]
    sid = args.id or next(x.strip() for x in open(dc["id_list"], encoding="utf-8") if x.strip())
    C = int(round(dc["chunk_s"] * dc["model_rate"]))
    ds = PitchFixDataset([sid], dc["cache_dir"], dc["alignment_dir"], C,
                         is_train=False, seed=0)
    sample = ds[0]
    T = int(sample["valid_frames"])
    device = f"cuda:{args.gpu}"

    model = RvqAlignModel(model_config(cfg["model"])).to(device)
    load_ckpt(args.ckpt, model, None, None, warm=False)
    model.eval()
    feat_ts = sample["feat_ts"][:T].float().unsqueeze(0).to(device)
    feat_ot = sample["feat_ot"][:T].float().unsqueeze(0).to(device)
    codes_ts = sample["codes_ts"][:T].long().unsqueeze(0).to(device)
    codes_ot = sample["codes_ot"][:T].long().unsqueeze(0).to(device)
    with torch.no_grad():
        codes, f0_bins, latent = model.generate(
            feat_ts, feat_ot, codes_ts, codes_ot, readout=args.readout)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lat = latent[0].float().cpu().numpy().astype(np.float32)
    np.save(out / f"{sid}_lat.npy", lat)
    np.save(out / f"{sid}_codes.npy", codes[0].cpu().numpy().astype(np.int16))
    np.save(out / f"{sid}_f0_bins.npy", f0_bins[0].cpu().numpy().astype(np.int64))

    # The model's discrete RVQ/F0 output is decoded by the frozen ACE-Step VAE.
    vae = load_vae(device=device, dtype="float32")
    wav = decode_chunked(latent[0].float(), vae, dtype=torch.float32)
    sf.write(out / f"{sid}_corrected.wav", wav.T.numpy(), SR)
    del vae
    torch.cuda.empty_cache()

    target_codes = sample["codes_ori"][:T].numpy()
    target_f0 = sample["f0_bins_ori"][:T].numpy()
    metrics = {
        "id": sid,
        "checkpoint": str(args.ckpt),
        "frames": T,
        "seconds": T / dc["model_rate"],
        "readout": args.readout,
        "free_run_rvq_accuracy": float((codes[0].cpu().numpy() == target_codes).mean()),
        "free_run_f0_accuracy": float((f0_bins[0].cpu().numpy() == target_f0).mean()),
        "generated_voiced_fraction": float((f0_bins[0].cpu().numpy() > 0).mean()),
        "target_voiced_fraction": float((target_f0 > 0).mean()),
        "latent_shape": list(lat.shape),
        "wav_shape": list(wav.shape),
        "wav_finite": bool(np.isfinite(wav.numpy()).all()),
        "corrected_wav": str(out / f"{sid}_corrected.wav"),
    }
    (out / f"{sid}_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Save references for direct listening; no source audio is modified.
    for name, path in (("ori", ROOT / "data/audio_ori" / f"{sid}.m4a"),
                       ("outtune", ROOT / "data/audio_outtune_ext" / f"{sid}.m4a")):
        ref = decode_audio_stereo(path)[:, :T * 1920]
        sf.write(out / f"{sid}_{name}.wav", ref.T.numpy(), SR)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
