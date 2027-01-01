#!/usr/bin/env python3
"""真修音: 复用已有 work 目录的 ts_map, 只换"参考 f0 由哪个提取器给出"。

管线与 samoye_resynth_refined.py 默认模式一致:
  ts_map 把参考 f0 覆盖到用户时间轴 (100Hz) -> 用户 ppg/vec + 用户音色 -> 合成
唯一变量: f0_ref 来自 crepe / rmvpe / hybrid(crepe+rmvpe 八度仲裁)

产物: <work>/tune__{crepe,rmvpe,hybrid}.wav
用法: CUDA_VISIBLE_DEVICES=N python synth_hybrid_tune.py <gpu> <work_dir> [work_dir ...]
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


def load_all():
    import argparse
    ns = argparse.Namespace(
        config=str(ROOT / "samoye/configs/sovits_spk_1700h.yaml"),
        model=str(ROOT / "samoye/vits_pretrain/sovits_spk_1700h_0020.pt"),
        whisper_ckpt=str(ROOT / "samoye/whisper_pretrain/large-v2.pt"),
        hubert_ckpt=str(ROOT / "samoye/hubert_pretrain/hubert-soft-0d54a1f4.pt"),
        spk_encoder="inner")
    return ac.load_models(ns)


def f0_set(wav, device):
    """一次提取, 返回三种 f0 (100Hz)。"""
    r = hy.extract(str(wav), device=str(device), do_pyin=False)
    return {"crepe": r["crepe_raw"], "rmvpe": r["rmvpe"], "hybrid": r["f0"]}, r


def overwrite(f0_user, f0_ref, amap):
    """默认模式: 参考 f0 经 ts_map 顺映射覆盖用户时间轴 (与线上同口径)。"""
    n_user = len(f0_user)
    i = np.arange(n_user)
    t = np.clip(i // 4, 0, len(amap) - 1)
    j = np.clip(amap[t] * 4 + (i % 4), 0, len(f0_ref) - 1)
    ref_vals = f0_ref[j]
    covered = ((i // 4) < len(amap)) & (amap[t] >= 0)
    voiced_ref = ref_vals > 0
    out = np.asarray(f0_user, dtype=np.float32).copy()
    m = covered & voiced_ref
    out[m] = ref_vals[m]
    return out, int(m.sum())


def main():
    gpu = int(sys.argv[1])
    works = [Path(p) for p in sys.argv[2:]]
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(gpu)
    ac.DEVICE = device
    md = load_all()

    for work in works:
        t0 = time.time()
        meta = json.loads((work / "pair_meta.json").read_text())
        stem = meta["stem"]
        amap = np.load(work / "ts_map_refined.npy").astype(np.int64)
        u_wav, r_wav = work / "target_input.wav", work / "reference_input.wav"

        u_set, ru = f0_set(u_wav, device)
        r_set, rr = f0_set(r_wav, device)

        ppg = ac.extract_ppg(md["whisper"], str(u_wav))
        vec = ac.extract_vec(md["hubert"], str(u_wav))
        pg2 = torch.FloatTensor(np.repeat(ppg, 2, 0))
        vc2 = torch.FloatTensor(np.repeat(vec, 2, 0))
        sr_out = int(md["hp"].data.sampling_rate)

        info = {"work": work.name, "stem": stem, "sr": sr_out,
                "amap_frames": int(len(amap)),
                "ref_voiced_frac": {k: round(float((v > 0).mean()), 3)
                                    for k, v in r_set.items()},
                "user_voiced_frac": {k: round(float((v > 0).mean()), 3)
                                     for k, v in u_set.items()}}
        for name in ("crepe", "rmvpe", "hybrid"):
            f0_out, n_cov = overwrite(u_set[name], r_set[name], amap)
            pit = torch.FloatTensor(np.asarray([int(x) for x in f0_out], dtype=np.float32))
            out = ac.svc_infer(md["model"], [str(work / "_spk_samoye.wav")], pit,
                               pg2, vc2, md["hp"], device)
            out = np.clip(out, -1, 1)
            dst = work / f"tune__{name}.wav"
            sf.write(str(dst), (out * 32767).astype(np.int16), sr_out)
            info[name] = {"wav": dst.name, "seconds": round(len(out) / sr_out, 2),
                          "f0_covered": n_cov,
                          "f0_cover_frac": round(n_cov / max(len(f0_out), 1), 3)}
        info["wall_seconds"] = round(time.time() - t0, 1)
        (work / "tune_f0stats.json").write_text(
            json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("OK", work.name, info["wall_seconds"], flush=True)


if __name__ == "__main__":
    main()
