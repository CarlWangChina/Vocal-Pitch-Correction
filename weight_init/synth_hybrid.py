#!/usr/bin/env python3
"""自重组合成: 同一段音频, ppg/vec/spk 完全一致, 只换 f0 输入。

三个变体
  crepe   线上现状 (crepe 100Hz, int 取整)
  rmvpe   rmvpe 原样
  hybrid  crepe 微曲线 + rmvpe 八度仲裁 (方案 A 定稿参数)

用途: 隔离 f0 输入这一个变量, 直接听八度错修没修对、音质有没有掉。

用法:
  CUDA_VISIBLE_DEVICES=N python synth_hybrid.py <out_dir> <gpu> <audio1> [audio2 ...]

产物: <out_dir>/<stem>__{crepe,rmvpe,hybrid}.wav  +  <stem>__f0stats.json
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))
WEIGHT = ROOT / "weight_init"
sys.path.insert(0, str(ROOT / "script/data_preprocess"))
sys.path.insert(0, str(WEIGHT))
import audio_convert as ac  # noqa: E402
import hybrid_f0 as hy  # noqa: E402


def to_wav16(src, dst):
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn",
                    "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(dst)],
                   check=True)


def load_all():
    ns = __import__("argparse").Namespace(
        config=str(ROOT / "samoye/configs/sovits_spk_1700h.yaml"),
        model=str(ROOT / "samoye/vits_pretrain/sovits_spk_1700h_0020.pt"),
        whisper_ckpt=str(ROOT / "samoye/whisper_pretrain/large-v2.pt"),
        hubert_ckpt=str(ROOT / "samoye/hubert_pretrain/hubert-soft-0d54a1f4.pt"),
        spk_encoder="inner")
    return ac.load_models(ns)


def synth_one(md, spk_wav, f0, ppg, vec, device):
    """f0/pit 与 ppg/vec 都是 100Hz/50Hz 原始帧率; ppg/vec repeat 2 到 100Hz。"""
    pit = torch.FloatTensor(np.asarray(f0, dtype=np.float32))
    out = ac.svc_infer(md["model"], [str(spk_wav)], pit,
                       torch.FloatTensor(np.repeat(ppg, 2, 0)),
                       torch.FloatTensor(np.repeat(vec, 2, 0)),
                       md["hp"], device)
    return np.clip(out, -1, 1)


def main():
    out_dir = Path(sys.argv[1])
    gpu = int(sys.argv[2])
    files = [Path(p) for p in sys.argv[3:]]
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(gpu)
    ac.DEVICE = device

    md = load_all()
    for f in files:
        t0 = time.time()
        stem = f.stem
        w16 = out_dir / f"_{stem}_16k.wav"
        to_wav16(f, w16)

        r = hy.extract(str(w16), device=str(device), do_pyin=False)
        y = hy._to_16k(str(w16))
        ppg = ac.extract_ppg(md["whisper"], str(w16))
        vec = ac.extract_vec(md["hubert"], str(w16))

        variants = {
            "crepe": r["crepe_raw"],
            "rmvpe": r["rmvpe"],
            "hybrid": r["f0"],
        }
        sr_out = int(md["hp"].data.sampling_rate)
        info = {"file": f.name, "stem": stem, "sr": sr_out,
                "crepe_frames": int(len(r["crepe_raw"])),
                "rmvpe_frames": int(len(r["rmvpe"])),
                "hybrid_frames": int(len(r["f0"])),
                "switched_ratio": round(float(r["switched_ratio"]), 4),
                "switched_frames": int(r["switched_frames"]),
                "voiced_frames": int(r["voiced_frames"])}
        for name, f0 in variants.items():
            # 与线上一致: f0 -> int 取整
            f0i = np.asarray([int(x) for x in f0], dtype=np.float32)
            out = synth_one(md, w16, f0i, ppg, vec, device)
            dst = out_dir / f"{stem}__{name}.wav"
            sf.write(str(dst), (out * 32767).astype(np.int16), sr_out)
            info[name] = {"wav": dst.name, "seconds": round(len(out) / sr_out, 1),
                          "nonint_frames": int((np.abs(f0 - f0i) > 1e-6).sum())}
        info["wall_seconds"] = round(time.time() - t0, 1)
        w16.unlink(missing_ok=True)
        (out_dir / f"{stem}__f0stats.json").write_text(
            json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("OK", stem, info["switched_ratio"], info["wall_seconds"], flush=True)


if __name__ == "__main__":
    main()
