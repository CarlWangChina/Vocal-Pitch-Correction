"""FSQ round-trip across the 8 test songs (dry vocals).

Loads the VAE once, then for each song encodes a 30s segment, decodes the
baseline and FSQ-quantized latents, and reports per-song SNR.  Saves the
baseline + L17 wavs per song for listening.
"""
import os
import subprocess

import numpy as np
import soundfile as sf
import torch

VADIR = str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/models/ace-step/vae"
ORI = "/mnt/nvme0n1p1/audio_edit/data/audio_ori"
OUT = str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/audio_align_ace/output_8songs"
SONGS = [181950, 188067, 197644, 200070, 201297, 202501, 203030, 203150]
LEVELS = [9, 13, 17]
SR = 48000


def load_m4a(path, ss=30.0, dur=30.0):
    cmd = ["ffmpeg", "-v", "error", "-ss", str(ss), "-t", str(dur), "-i", path,
           "-f", "f32le", "-ac", "2", "-ar", str(SR), "pipe:1"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    x = np.frombuffer(raw, dtype=np.float32).reshape(-1, 2)  # [S, 2]
    return torch.from_numpy(x).T  # [2, S]


def save_audio(wav, path):
    sf.write(path, wav.T.numpy(), SR, subtype="PCM_16")


def fsq_quantize(z, levels):
    scale = z.abs().amax(dim=0, keepdim=True).clamp(min=1e-6)
    z_norm = (z / scale).clamp(-1.0, 1.0)
    L = float(levels)
    q = torch.round((z_norm + 1.0) * (L - 1.0) / 2.0).clamp(0.0, L - 1.0)
    z_hat = (2.0 * q / (L - 1.0) - 1.0) * scale
    return z_hat


def snr_db(ref, est):
    ref = ref.reshape(-1).double()
    est = est.reshape(-1).double()
    noise = (ref - est).pow(2).mean()
    sig = ref.pow(2).mean()
    return 10.0 * np.log10(sig / noise) if noise > 0 else float("inf")


def main():
    os.makedirs(OUT, exist_ok=True)
    device = "cuda:0"
    from diffusers.models import AutoencoderOobleck
    print("[load] VAE ...")
    vae = AutoencoderOobleck.from_pretrained(VADIR).to(device).eval()

    header = "  %8s  %12s  %12s  %12s  %12s" % ("song", "base SNR", "L9 vs base", "L13 vs base", "L17 vs base")
    print(header)
    rows = []
    for sid in SONGS:
        path = os.path.join(ORI, "%d.m4a" % sid)
        audio = load_m4a(path).to(device)  # [2, S]
        with torch.inference_mode():
            lat = vae.encode(audio.unsqueeze(0)).latent_dist.mode()
        lat = lat[0].transpose(0, 1)  # [T, 64]
        orig = audio.float().cpu()

        def decode(z):
            with torch.inference_mode():
                out = vae.decode(z.transpose(0, 1).unsqueeze(0)).sample
            return out[0].float().cpu()

        base = decode(lat)
        base_snr = snr_db(orig, base)
        save_audio(base, os.path.join(OUT, "%d_baseline.wav" % sid))
        vals = [base_snr]
        for L in LEVELS:
            zq = fsq_quantize(lat, L)
            wav = decode(zq)
            s = snr_db(base, wav)
            vals.append(s)
            if L == 17:
                save_audio(wav, os.path.join(OUT, "%d_L17.wav" % sid))
        print("  %8d  %12.2f  %12.2f  %12.2f  %12.2f" % (sid, *vals))
        rows.append((sid, *vals))
        del audio, lat, orig, base

    print("\nDone. Outputs in", OUT)


if __name__ == "__main__":
    main()
