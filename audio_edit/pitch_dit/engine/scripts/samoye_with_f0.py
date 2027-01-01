#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""samoye 重合成，但 f0 不自己提——直接注入指定 100Hz 曲线（与 pitch_dit 同一条 f0_target）。

用法:
  python samoye_with_f0.py --work-dir <audio_test_11_out/<name>__default/work> \
      --f0-npy <tune_out_11/<name>/f0_target.npy> --out-wav <out.wav> [--gpu 0]

内容特征(ppg/vec)/音色(spk)来自用户 target_input.wav，f0 完全用 --f0-npy
（整型化与线上 ac.extract_pitch 口径一致）。输出 32k mono wav + metrics json
（输出 rmvpe f0 vs 注入 f0）。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path("/data/code/PythonProjects/pitchfix")
WEIGHT = ROOT / "weight_init"
sys.path.insert(0, str(ROOT / "script/data_preprocess"))
sys.path.insert(0, str(WEIGHT))
ENGINE = Path("/data/nfs/xiaoyu/audio_edit/pitch_dit/engine")
sys.path.insert(0, str(ENGINE / "scripts"))
sys.path.insert(0, str(ENGINE))

import audio_convert as ac  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work-dir", required=True)
    p.add_argument("--f0-npy", required=True)
    p.add_argument("--out-wav", required=True)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--spk-seconds", type=float, default=30.0)
    args = p.parse_args()

    t0 = time.time()
    work = Path(args.work_dir)
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(args.gpu)
    ac.DEVICE = device

    f0_in = np.load(args.f0_npy).astype(np.float32)          # 100Hz, 用户时间轴
    f0_out = np.asarray([int(v) for v in f0_in], dtype=np.float32)  # 线上口径整型化

    ns = argparse.Namespace(
        config=str(ROOT / "samoye/configs/sovits_spk_1700h.yaml"),
        model=str(ROOT / "samoye/vits_pretrain/sovits_spk_1700h_0020.pt"),
        whisper_ckpt=str(ROOT / "samoye/whisper_pretrain/large-v2.pt"),
        hubert_ckpt=str(ROOT / "samoye/hubert_pretrain/hubert-soft-0d54a1f4.pt"),
        spk_encoder="inner")
    md = ac.load_models(ns)

    user_wav = work / "target_input.wav"
    ppg = ac.extract_ppg(md["whisper"], str(user_wav))
    vec = ac.extract_vec(md["hubert"], str(user_wav))

    spk = work / "_spk_samoye.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(user_wav), "-vn",
                    "-t", "%.1f" % max(args.spk_seconds, 1.0), "-ac", "1",
                    "-ar", "16000", "-c:a", "pcm_s16le", str(spk)], check=True)
    out = ac.svc_infer(md["model"], [str(spk)],
                       torch.FloatTensor(f0_out),
                       torch.FloatTensor(np.repeat(ppg, 2, 0)),
                       torch.FloatTensor(np.repeat(vec, 2, 0)),
                       md["hp"], ac.DEVICE)
    out = np.clip(out, -1, 1)
    sr_out = int(md["hp"].data.sampling_rate)
    Path(args.out_wav).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(args.out_wav), (out * 32767).astype(np.int16), sr_out)

    # metrics: 输出的 rmvpe f0 vs 注入的同一条 f0
    import tune_pipeline as tp
    dev = f"cuda:{args.gpu}"
    f0_o = tp.rmvpe_100(Path(args.out_wav), dev).astype(np.float64)
    ft = np.asarray(f0_in, dtype=np.float64)
    n = min(len(f0_o), len(ft))
    m = (f0_o[:n] > 0) & (ft[:n] > 0)
    cents = float(np.median(np.abs(np.log2(f0_o[:n][m] / ft[:n][m])) * 1200)) if m.sum() else None
    res = {"out_wav": str(args.out_wav), "sr": sr_out,
           "seconds": round(len(out) / sr_out, 1),
           "f0_src": args.f0_npy, "f0_len": int(len(f0_in)),
           "f0_voiced_frac": round(float((f0_in > 0).mean()), 4),
           "out_vs_injected_cents_median": round(cents, 2) if cents is not None else None,
           "paired_frames": int(m.sum()),
           "wall_seconds": round(time.time() - t0, 1)}
    Path(str(args.out_wav) + ".metrics.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
