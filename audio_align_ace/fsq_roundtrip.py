"""FSQ round-trip ablation for ACE-Step 1.5 VAE (AutoencoderOobleck).

Freeze the VAE, quantize its 64-dim / 25 Hz continuous latent with FSQ
(no codebook, no retraining), decode back, and measure whether it is
still audible.  The ONLY difference between the baseline and the FSQ
outputs is the quantization, so any audible degradation is attributable
to FSQ alone.

Usage:
  python fsq_roundtrip.py --input <audio> [--outdir <dir>] [--levels 5 9 17]
"""
import argparse
import os

import numpy as np
import soundfile as sf
import torch
import torchaudio

VADIR = str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/models/ace-step/vae"


def load_audio(path, sr=48000, max_sec=None):
    """Load audio via soundfile, resample to sr, upmix/mixdown to stereo."""
    data, orig_sr = sf.read(path, always_2d=True)  # [S, C] float in [-1, 1]
    wav = torch.from_numpy(data).T  # [C, S]
    if orig_sr != sr:
        wav = torchaudio.functional.resample(wav, orig_sr, sr)
    if wav.shape[0] == 1:
        wav = wav.repeat(2, 1)
    elif wav.shape[0] > 2:
        wav = wav[:2]
    if max_sec is not None:
        wav = wav[:, : int(max_sec * sr)]
    return wav  # [2, S]


def save_audio(wav, path, sr):
    """Save [C, S] float tensor to a wav file via soundfile."""
    sf.write(path, wav.T.numpy(), sr)


def fsq_quantize(z, levels):
    """FSQ with per-dim [-1, 1] normalization based on per-dim abs-max.

    Args:
        z: [T, D] float latent.
        levels: odd int >= 3 (number of bins per dim).

    Returns:
        z_hat: [T, D] dequantized latent (same scale as z).
        info: dict with per-dim scale and mean |error|.
    """
    assert levels >= 3 and levels % 2 == 1, "FSQ levels must be an odd int >= 3"
    scale = z.abs().amax(dim=0, keepdim=True).clamp(min=1e-6)  # [1, D]
    z_norm = (z / scale).clamp(-1.0, 1.0)
    L = float(levels)
    q = torch.round((z_norm + 1.0) * (L - 1.0) / 2.0).clamp(0.0, L - 1.0)
    z_norm_hat = 2.0 * q / (L - 1.0) - 1.0
    z_hat = z_norm_hat * scale
    err = (z - z_hat).abs().mean().item()
    info = {"scale_absmax": scale.abs().amax().item(),
            "mean_abs_err": err,
            "bits_per_frame": z.shape[-1] * np.log2(levels)}
    return z_hat, info


def snr_db(ref, est):
    """Signal-to-noise ratio in dB (ref = reference signal)."""
    ref = ref.reshape(-1).double()
    est = est.reshape(-1).double()
    noise = (ref - est).pow(2).mean()
    sig = ref.pow(2).mean()
    if noise <= 0:
        return float("inf")
    return 10.0 * np.log10(sig / noise)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--outdir", default=str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/audio_align_ace/output")
    ap.add_argument("--levels", type=int, nargs="+", default=[5, 9, 17])
    ap.add_argument("--max-sec", type=float, default=30.0)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    device = "cuda:%d" % args.gpu
    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16

    from diffusers.models import AutoencoderOobleck
    print("[load] VAE from %s (dtype=%s)" % (VADIR, args.dtype))
    vae = AutoencoderOobleck.from_pretrained(VADIR)
    vae = vae.to(device=device, dtype=dtype).eval()

    print("[load] audio %s" % args.input)
    audio = load_audio(args.input, max_sec=args.max_sec).to(device)
    print("       audio shape %s (stereo, %.2fs)" % (tuple(audio.shape), audio.shape[-1] / 48000.0))

    with torch.inference_mode():
        latents = vae.encode(audio.unsqueeze(0).to(dtype)).latent_dist.mode()
    latents = latents[0].transpose(0, 1)  # [T, 64]
    T, D = latents.shape
    print("[encode] latent %s -> %.2fs @ 25Hz, %d dims" % (tuple(latents.shape), T / 25.0, D))
    print("         latent stats: min=%.3f max=%.3f mean=%.3f std=%.3f"
          % (latents.min(), latents.max(), latents.mean(), latents.std()))

    def decode(z_TD):
        z = z_TD.transpose(0, 1).unsqueeze(0)  # [1, 64, T]
        with torch.inference_mode():
            out = vae.decode(z.to(device, dtype=dtype)).sample
        return out[0].float().cpu()  # [2, S]

    base_wav = decode(latents)
    orig_wav = audio.float().cpu()
    base_snr = snr_db(orig_wav, base_wav)
    save_audio(base_wav, os.path.join(args.outdir, "baseline_noquant.wav"), 48000)
    print("[baseline] VAE round-trip (no quant) SNR vs input = %.2f dB" % base_snr)

    results = []
    for L in args.levels:
        z_hat, info = fsq_quantize(latents, L)
        wav = decode(z_hat)
        save_audio(wav, os.path.join(args.outdir, "fsq_L%d.wav" % L), 48000)
        snr_vs_base = snr_db(base_wav, wav)
        snr_vs_orig = snr_db(orig_wav, wav)
        print("[FSQ L=%3d] bits/frame=%6.1f  latent |err|=%.4f  SNR vs baseline=%5.2f dB  SNR vs input=%5.2f dB"
              % (L, info["bits_per_frame"], info["mean_abs_err"], snr_vs_base, snr_vs_orig))
        results.append((L, info["bits_per_frame"], snr_vs_base, snr_vs_orig))

    print("\nSummary (higher SNR = better):")
    print("  %3s %10s %12s %13s" % ("L", "bits/frame", "SNR vs base", "SNR vs input"))
    for L, bp, sb, so in results:
        print("  %3d %10.1f %12.2f %13.2f" % (L, bp, sb, so))
    print("\nDone. Outputs in", args.outdir)


if __name__ == "__main__":
    main()
