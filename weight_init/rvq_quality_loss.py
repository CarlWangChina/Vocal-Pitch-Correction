#!/usr/bin/env python3
"""Measure the RVQ+VAE codec quality floor on test_2 target audio.

For each pair's target_input.wav:
  (a) VAE roundtrip only (encode -> decode, no quantization)
  (b) RVQ 16-layer quantize -> dequantize -> decode
Metrics vs the original: SI-SDR, log-spectral distance (LSD), log-mel Pearson r.
This bounds the quality loss that the RVQ route imposes BEFORE generation errors.
"""
from __future__ import annotations

import os
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))
WEIGHT = ROOT / "weight_init"
sys.path.insert(0, str(ROOT / "audio_align_ace"))
from vae_fsq import SR, decode_chunked, encode_chunked, load_vae  # noqa: E402

CODEBOOK = ROOT / "audio_align_ace_rvq/rvq_codebook.npy"


def _align(ref: np.ndarray, est: np.ndarray):
    n = min(len(ref), len(est))
    return ref[:n], est[:n]


def si_sdr(ref: np.ndarray, est: np.ndarray) -> float:
    ref, est = _align(ref, est)
    ref = ref - ref.mean()
    est = est - est.mean()
    alpha = (ref @ est) / max(ref @ ref, 1e-12)
    tgt = alpha * ref
    return float(10 * np.log10(max((tgt @ tgt) / max(((est - tgt) @ (est - tgt)), 1e-12), 1e-12)))


def logspec(x: np.ndarray, nfft=2048, hop=480):
    frames = 1 + (len(x) - nfft) // hop
    if frames <= 0:
        return np.zeros((0, nfft // 2 + 1))
    idx = np.arange(nfft)[None, :] + hop * np.arange(frames)[:, None]
    X = np.abs(np.fft.rfft(x[idx] * np.hanning(nfft), axis=1))
    return np.log(np.maximum(X, 1e-8))


def lsd(ref: np.ndarray, est: np.ndarray) -> float:
    ref, est = _align(ref, est)
    a, b = logspec(ref), logspec(est)
    n = min(len(a), len(b))
    return float(np.sqrt(np.mean((a[:n] - b[:n]) ** 2)))


def mel_corr(ref: np.ndarray, est: np.ndarray) -> float:
    ref, est = _align(ref, est)
    a, b = logspec(ref)[..., ::4], logspec(est)[..., ::4]  # 粗 mel 代理
    n = min(len(a), len(b))
    a, b = a[:n].ravel(), b[:n].ravel()
    if a.std() < 1e-8 or b.std() < 1e-8:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def rvq_quantize(lat: np.ndarray, cb: np.ndarray) -> np.ndarray:
    """lat (T,64) -> codes (Q,T) greedy residual k-means assign."""
    x = lat.copy().astype(np.float32)
    codes = np.zeros((cb.shape[0], lat.shape[0]), dtype=np.int64)
    for q in range(cb.shape[0]):
        d = (x[:, None, :] - cb[q][None, :, :])
        codes[q] = (d * d).sum(-1).argmin(1)
        x -= cb[q][codes[q]]
    return codes


def rvq_dequantize(codes: np.ndarray, cb: np.ndarray) -> np.ndarray:
    out = np.zeros((codes.shape[1], cb.shape[2]), dtype=np.float32)
    for q in range(cb.shape[0]):
        out += cb[q][codes[q]]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=str(WEIGHT / "manual_test/test_2_outputs"))
    p.add_argument("--gpu", type=int, default=2)
    args = p.parse_args()
    device = f"cuda:{args.gpu}"
    vae = load_vae(device=device, dtype="float32")
    cb = np.load(CODEBOOK)
    rows = []
    for d in sorted(Path(args.root).glob("*/*/")):
        wav_path = d / "target_input.wav"
        if not wav_path.is_file():
            continue
        wav, _ = sf.read(str(wav_path))  # (S,2) float
        mono = wav.mean(axis=1)
        w = torch.from_numpy(wav.T).float().to(device)  # encode_chunked: [2,S]
        with torch.no_grad():
            lat = encode_chunked(w, vae)
            lat = lat.cpu().numpy().astype(np.float32)
            dec_vae = decode_chunked(torch.from_numpy(lat).to(device), vae).T.cpu().numpy()
            codes = rvq_quantize(lat, cb)
            lat_q = rvq_dequantize(codes, cb)
            dec_rvq = decode_chunked(torch.from_numpy(lat_q).to(device), vae).T.cpu().numpy()
        dec_vae = dec_vae[:len(mono)]
        dec_rvq = dec_rvq[:len(mono)]
        row = {
            "pair": d.parent.name + "/" + d.name,
            "seconds": round(len(mono) / SR, 1),
            "vae_sisdr": round(si_sdr(mono, dec_vae.mean(axis=1)), 2),
            "rvq_sisdr": round(si_sdr(mono, dec_rvq.mean(axis=1)), 2),
            "vae_lsd": round(lsd(mono, dec_vae.mean(axis=1)), 3),
            "rvq_lsd": round(lsd(mono, dec_rvq.mean(axis=1)), 3),
            "vae_melcorr": round(mel_corr(mono, dec_vae.mean(axis=1)), 4),
            "rvq_melcorr": round(mel_corr(mono, dec_rvq.mean(axis=1)), 4),
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    out = WEIGHT / "manual_test/rvq_quality_loss.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    print("saved:", out)


if __name__ == "__main__":
    main()
