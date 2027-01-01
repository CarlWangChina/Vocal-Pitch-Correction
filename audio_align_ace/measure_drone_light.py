#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轻量 GAN(adv0.3/fm0.3) step2000 预测 latent 的 250Hz drone 测量。
只测 2000/ 目录(已被轻量 GAN 的 step2000 eval 覆盖), 对比 GT 地板。
参照: 纯CE step2000 平均 excess = +10.9dB; 重GAN(adv1.0/fm2.0) step3000 = +6.8dB。
CPU 解码, 不占训练 GPU。
"""
import os
import numpy as np
import torch

from vae_fsq import SR, decode_chunked, fsq_decode, load_scale, load_vae

TEST_IDS = ["181950", "188067", "197644", "200070", "201297", "202501", "203030", "203150"]
ROOT = str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + ""
CACHE = f"{ROOT}/data/cache"
SCALE = f"{ROOT}/audio_align_ace/fsq_scale.npy"
OUT = f"{ROOT}/test_output/audio_align_ace"


def tone_db(wav, f0=250.0, half=2.0):
    x = np.asarray(wav.mean(axis=0), dtype=np.float64)
    X = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / SR)
    sel = (f >= f0 - half) & (f <= f0 + half)
    return 10 * np.log10(X[sel].sum() + 1e-12)


def main():
    torch.set_num_threads(20)
    vae = load_vae(device="cpu", dtype="float32")
    scale = load_scale(SCALE)

    excesses = []
    for sid in TEST_IDS:
        try:
            z = np.load(f"{CACHE}/ori/{sid}.npz", allow_pickle=False)
            lat = torch.from_numpy(np.load(f"{OUT}/2000/{sid}_lat.npy").astype(np.float32))
            T = lat.shape[0]
            gt_codes = torch.from_numpy(z["fsq_codes"][:T].astype(np.int64))
            lat_gt = fsq_decode(gt_codes, scale, 17)

            g = tone_db(decode_chunked(lat_gt, vae))
            a = tone_db(decode_chunked(lat, vae))
            excesses.append(a - g)
            print(f"[{sid}] T={T} GT={g:6.1f}dB  light2k={a:6.1f}dB  excess={a-g:+6.1f}dB", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[{sid}] 失败: {e}", flush=True)

    if excesses:
        ex = np.array(excesses)
        print(f"\n===== 轻量 GAN step2000 平均 excess = {ex.mean():+.1f}dB "
              f"(n={len(ex)}, min={ex.min():+.1f}, max={ex.max():+.1f}) =====")
        print("参照: 纯CE step2000 = +10.9dB | 重GAN(1.0/2.0) step3000 = +6.8dB")


if __name__ == "__main__":
    main()
