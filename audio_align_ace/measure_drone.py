#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""对比 step2000(纯CE) vs step3000(GAN) 预测 latent 解码后的 250Hz drone 能量,
并给出 GT(完美预测) 参考地板。CPU 解码, 不占训练 GPU。

三方口径一致(同一 30s 窗口), 核心结论 = step3000 - step2000 的 250Hz dB 差。
"""
import os
import numpy as np
import torch

from vae_fsq import SR, decode_chunked, fsq_decode, load_scale, load_vae

TEST_IDS = ["181950", "188067", "197644", "200070", "201297", "202501", "203030", "203150"]
ROOT = str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + ""
CACHE = f"{ROOT}/data/cache"
SCALE = f"{ROOT}/audio_align_ace/fsq_scale.npy"
OUT_BASE = f"{ROOT}/test_output/audio_align_ace"


def tone_db(wav, f0=250.0, half=2.0):
    x = np.asarray(wav.mean(axis=0), dtype=np.float64)
    X = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / SR)
    sel = (f >= f0 - half) & (f <= f0 + half)
    return 10 * np.log10(X[sel].sum() + 1e-12)


def total_db(wav):
    x = np.asarray(wav.mean(axis=0), dtype=np.float64)
    return 10 * np.log10((x ** 2).mean() + 1e-12)


def main():
    torch.set_num_threads(20)
    vae = load_vae(device="cpu", dtype="float32")
    scale = load_scale(SCALE)

    rows = []
    for sid in TEST_IDS:
        try:
            z = np.load(f"{CACHE}/ori/{sid}.npz", allow_pickle=False)
            lat_2k = torch.from_numpy(np.load(f"{OUT_BASE}/2000/{sid}_lat.npy").astype(np.float32))
            lat_3k = torch.from_numpy(np.load(f"{OUT_BASE}/3000/{sid}_lat.npy").astype(np.float32))
            T = lat_2k.shape[0]
            assert lat_3k.shape[0] == T, "step2000/3000 帧数不一致"
            gt_codes = torch.from_numpy(z["fsq_codes"][:T].astype(np.int64))
            lat_gt = fsq_decode(gt_codes, scale, 17)

            row = {"sid": sid, "T": T}
            for name, lat in [("gt", lat_gt), ("step2000", lat_2k), ("step3000", lat_3k)]:
                wav = decode_chunked(lat, vae)          # [2,S]
                row[name] = tone_db(wav, 250)
                row[name + "_tot"] = total_db(wav)
                print(f"[{sid}] T={T} {name:8s}: total={row[name+'_tot']:6.1f}dB  250Hz={row[name]:6.1f}dB", flush=True)
            rows.append(row)
        except Exception as e:  # noqa: BLE001
            print(f"[{sid}] 失败: {e}", flush=True)

    print("\n===== 汇总 (250Hz dB, 同 30s 窗口) =====")
    print("sid        GT(地板)  step2000  step3000  Δ(3k-2k)")
    for r in rows:
        d = r["step3000"] - r["step2000"]
        print(f"{r['sid']}   {r['gt']:7.1f}  {r['step2000']:8.1f}  {r['step3000']:8.1f}  {d:+6.1f}")
    if rows:
        g = float(np.mean([r["gt"] for r in rows]))
        a = float(np.mean([r["step2000"] for r in rows]))
        b = float(np.mean([r["step3000"] for r in rows]))
        print(f"平均        {g:7.1f}  {a:8.1f}  {b:8.1f}  {b-a:+6.1f}")
        print("\n注: 本脚本 30s 窗口, 地板比 memory 里 8s 口径(6.5dB)整体高约 11.5dB, "
              "只看 step3000-step2000 的 delta 即可。")


if __name__ == "__main__":
    main()
