#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""控制实验: 分离"纯时间移位"与"纯音高漂移"对 VAE latent SNR 的影响。

验证 warp_ceiling.py 的 2dB 结果是否真(即 timeshift 的音高漂移/相位伪影导致),
而非 DTW 在 latent 空间失效。
  (1) 纯时间移位: 把 ori 音频整体后移 k 帧再 encode, 对齐后测 latent SNR
      -> 若很高, 说明"纯时间移位"可恢复, 编码器接近时间等变。
  (2) 纯音高漂移: 把 ori 音频 resample r 倍(varispeed: 音高÷r, 时长×r)再 encode, 测 SNR
      -> r 对应 ±0.4 半音 = rubberband 段内局部音高漂移上限。
"""
import os
import numpy as np
import torch

from vae_fsq import SR, DOWNSAMPLE, decode_audio_stereo, encode_chunked, load_vae

ORI = str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/data/audio_ori/188067.m4a"


def latent_snr(a, b):
    num = (b.float() ** 2).sum().item()
    den = ((a.float() - b.float()) ** 2).sum().item()
    return 10 * np.log10(num / (den + 1e-12))


def resample_wav(wav, r):
    x = wav.float().unsqueeze(0)  # [1, 2, S]
    y = torch.nn.functional.interpolate(x, size=int(wav.shape[-1] * r), mode="linear",
                                       align_corners=False)
    return y[0]


def main():
    torch.set_num_threads(16)
    vae = load_vae(device="cpu", dtype="float32")

    wav_ori = decode_audio_stereo(ORI)[:, : int(8 * SR)]
    lat = encode_chunked(wav_ori, vae)

    print("=== (1) 纯时间移位 (ori 音频后移 k 帧再 encode) ===")
    for k in (1, 3, 5, 10, 25):
        sh = k * DOWNSAMPLE
        wav_shift = torch.cat([torch.zeros(2, sh), wav_ori[:, :-sh]], dim=1)
        lat_shift = encode_chunked(wav_shift, vae)
        T = min(lat.shape[0], lat_shift.shape[0])
        # 对齐: lat_shift[i] ≈ lat[i-k], 比 lat_shift[k:] vs lat[:T-k]
        snr = latent_snr(lat_shift[k:], lat[: T - k])
        print(f"  后移 {k:2d} 帧 ({k/25*1000:4.0f}ms): SNR={snr:6.2f} dB")

    print("=== (2) 纯音高漂移 (resample varispeed, 音高÷r, r=2^(cents/1200)) ===")
    for cents in (20, 40, 100):
        r = 2 ** (cents / 1200)
        wav_ps = resample_wav(wav_ori, r)
        lat_ps = encode_chunked(wav_ps, vae)
        T = min(lat.shape[0], lat_ps.shape[0])
        snr = latent_snr(lat_ps[:T], lat[:T])
        print(f"  {cents:3d} cents ({cents/100:.2f} 半音): SNR={snr:6.2f} dB")


if __name__ == "__main__":
    main()
