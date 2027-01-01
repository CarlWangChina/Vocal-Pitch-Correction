#!/usr/bin/env python3
"""End-to-end gate demo: singing + inserted TTS speech -> corrected singing
with the speech segment muted.

Steps:
  1. mixed = target_input[:at] + tts + target_input[at:]
  2. per-frame cost of mixed vs reference (trained aligner) -> CostGate -> mask
  3. ts_map from the original pair, shifted past the insertion point
  4. samoye SVC resynthesis with replaced f0, then waveform mute by mask
"""
from __future__ import annotations

import os
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))
WEIGHT = ROOT / "weight_init"
sys.path.insert(0, str(ROOT / "script/data_preprocess/audio_align"))
sys.path.insert(0, str(WEIGHT))
from samoye_feats import SamoyeExtractor  # noqa: E402
from prepare_toolcall_pair import build_model_feature  # noqa: E402
from frame_cost import load_aligner, frame_cost  # noqa: E402
from gate_model import CostGate, norm_cost  # noqa: E402

SR = 32000
PPG_DIM, VEC_DIM = 1280, 256
FEAT = PPG_DIM + VEC_DIM


def smooth_mask(mask100: np.ndarray, win: int = 100) -> np.ndarray:
    k = np.hanning(win)
    k /= k.sum()
    return np.convolve(mask100.astype(np.float32), k, mode="same")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work-dir", required=True,
                   help="原始纯歌唱 pair 的 work dir（含 target_input/reference_input/"
                        "reference_feature/ts_map_refined/pair_meta）")
    p.add_argument("--tts-wav", required=True)
    p.add_argument("--insert-sec", type=float, required=True)
    p.add_argument("--gate-ckpt", default=str(ROOT / "models/cost_gate/best.pt"))
    p.add_argument("--align-ckpt", default=str(ROOT / "models/f0_align_e2e/final.pt"))
    p.add_argument("--gpu", type=int, default=2)
    args = p.parse_args()
    torch.cuda.set_device(args.gpu)
    work = Path(args.work_dir)
    stem = json.loads((work / "pair_meta.json").read_text())["stem"]
    demo = work / "gate_demo"
    demo.mkdir(exist_ok=True)

    # 1. mixed audio
    # target_input.wav 是 48kHz, 先统一重采样到 32k 再按采样点拼接
    tgt_tmp = demo / "_tgt32.wav"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i",
                    str(work / "target_input.wav"), "-ar", str(SR), "-ac", "1",
                    str(tgt_tmp)], check=True)
    tgt, _ = sf.read(tgt_tmp)
    if tgt.ndim > 1:
        tgt = tgt.mean(axis=1)
    tts_tmp = demo / "_tts32.wav"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", args.tts_wav,
                    "-ar", str(SR), "-ac", "1", str(tts_tmp)], check=True)
    tts, _ = sf.read(tts_tmp)
    if tts.ndim > 1:
        tts = tts.mean(axis=1)
    if len(tts) > SR * 10:  # 限制插入长度 <= 10 s
        tts = tts[:SR * 10]
    at = int(args.insert_sec * SR)
    at = min(at, len(tgt) - SR)
    mixed = np.concatenate([tgt[:at], tts, tgt[at:]]).astype(np.float32)
    sf.write(demo / "mixed_input.wav", mixed, SR)

    # 2. features of mixed + cost + gate
    extractor = SamoyeExtractor(ROOT / "samoye", device=f"cuda:{args.gpu}",
                                need=("ppg", "vec", "f0"))
    tmp16 = demo / "_mixed16.wav"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i",
                    str(demo / "mixed_input.wav"), "-ar", "16000", "-ac", "1",
                    str(tmp16)], check=True)
    y16, _ = sf.read(tmp16)
    feat_mix, meta, _, _ = build_model_feature(extractor, y16.astype(np.float32))
    feat_ref = np.load(work / "reference_feature.npy")[:, :FEAT]

    # 先构建未门控的 ts_map（含插入点位移）, 作为 frame_cost 的粗对齐路径,
    # 避免大节奏偏差时目标尾部掉出对角带
    tsm = np.load(work / "ts_map_refined.npy").astype(np.int64)
    at25 = int(args.insert_sec * 25)
    total25 = meta["model25_frames"]
    orig25 = int(round(len(tgt) / SR * 25))
    tts25 = max(1, total25 - orig25)
    tsm_mix = np.zeros(total25, dtype=np.int64)
    keep = np.zeros(total25, dtype=bool)
    pre = min(at25, len(tsm), total25)
    tsm_mix[:pre] = tsm[:pre]
    keep[:pre] = True
    post_len = min(len(tsm) - pre, total25 - tts25 - pre)
    if post_len > 0:
        dst = np.arange(pre, pre + post_len) + tts25
        tsm_mix[dst] = tsm[pre:pre + post_len]
        keep[dst] = True

    aligner = load_aligner(args.align_ckpt, args.gpu)
    T = feat_mix.shape[0]
    path = tsm_mix[:T].copy()
    if T > len(tsm_mix):
        path = np.concatenate([path, np.arange(len(tsm_mix), T)])
    path[~keep[:len(path)]] = -1  # 未映射帧(插入段)回退对角

    gp = torch.load(args.gate_ckpt, map_location="cpu", weights_only=True)
    in_ch = int(gp.get("in_ch", 1))
    gate = CostGate(gp["kernel"], in_ch=in_ch).to(f"cuda:{args.gpu}")
    gate.load_state_dict(gp["model"])
    gate.eval()

    if in_ch == 3:
        # 多通道: [f0(log1p), pd, c_min]
        _, cmin = frame_cost(aligner, feat_mix[:, :FEAT], feat_ref, args.gpu,
                             path=path, want_min=True)
        sc = gp["scaler"]
        f0 = (feat_mix[:, FEAT] - sc["f0_mean"]) / sc["f0_std"]
        pd = (feat_mix[:, FEAT + 1] - sc["pd_mean"]) / sc["pd_std"]
        nc = norm_cost(cmin)
        valid = np.isfinite(nc)
        x3 = np.stack([np.where(np.isfinite(f0), f0, 0.0),
                       np.where(np.isfinite(pd), pd, 0.0),
                       np.where(valid, nc, 0.0)], axis=0).astype(np.float32)
        cov = np.isfinite(cmin)
        with torch.no_grad():
            g = gate(torch.from_numpy(x3[None]).to(f"cuda:{args.gpu}"))[0, 0] \
                .cpu().numpy()
        c = cmin
    else:
        c = frame_cost(aligner, feat_mix[:, :FEAT], feat_ref, args.gpu,
                       path=path)
        valid = np.isfinite(c)
        nc = norm_cost(c)
        nc_filled = np.where(valid, nc, 0.0)
        with torch.no_grad():
            g = gate(torch.from_numpy(
                nc_filled[None, None]).to(f"cuda:{args.gpu}"))[0, 0].cpu().numpy()
        cov = valid
    g[~cov] = 1.0  # 无参考覆盖的帧不静音、不修音
    mask25 = g > 0.5
    np.save(demo / "gate_prob.npy", g.astype(np.float32))
    np.save(demo / "frame_cost.npy", c.astype(np.float32))

    # 3. 门控掩码并入 ts_map（门控关闭的帧 -1, 保留原 f0）
    keep &= mask25  # 门控关掉的帧不修音
    tsm_out = tsm_mix.copy()
    tsm_out[~keep] = -1
    np.save(demo / "ts_map_gated.npy", tsm_out.astype(np.int32))

    # 4. synth via samoye_resynth_refined (unmapped frames keep own f0)
    shutil.copy(demo / "mixed_input.wav", demo / "target_input.wav")
    shutil.copy(work / "reference_input.wav", demo / "reference_input.wav")
    shutil.copy(work / "pair_meta.json", demo / "pair_meta.json")
    r = subprocess.run(
        ["/home/xiaoyu/anaconda3/envs/diffpitcher/bin/python", "-u",
         str(WEIGHT / "samoye_resynth_refined.py"),
         "--work-dir", str(demo), "--map-file", "ts_map_gated.npy",
         "--gpu", str(args.gpu)],
        capture_output=True, text=True)
    (demo / "samoye.log").write_text(r.stdout + r.stderr)
    synth_path = demo / f"{stem}_samoye_refined.wav"
    if not synth_path.exists():
        print(r.stderr[-2000:])
        raise SystemExit("samoye resynth failed")

    # 5. mute by gate mask (mask25 是 25Hz, 插值到波形采样率)
    wav, sr_wav = sf.read(synth_path)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    env = np.interp(np.arange(len(wav)) / sr_wav,
                    np.arange(len(mask25)) / 25.0,
                    smooth_mask(mask25.astype(np.float32), win=25),
                    left=1.0, right=1.0)
    gated = wav * env
    out = demo / f"{stem}_gated_output.wav"
    sf.write(out, gated.astype(np.float32), SR)

    sing_idx = np.concatenate([mask25[:at25], mask25[at25 + tts25:]])
    sing_valid = np.concatenate([cov[:at25], cov[at25 + tts25:]])
    stats = {
        "frames25": int(total25),
        "unaligned_frac": float((~cov).mean()),
        "gate_open_frac": float(mask25.mean()),
        "speech_region_open_frac": float(mask25[at25:at25 + tts25].mean()),
        "singing_region_open_frac": float(sing_idx[sing_valid].mean()),
        "mean_cost_speech": float(np.nanmean(c[at25:at25 + tts25])),
        "mean_cost_singing": float(np.nanmean(np.concatenate(
            [c[:at25][cov[:at25]], c[at25 + tts25:][cov[at25 + tts25:]]]))),
        "mixed_input": str(demo / "mixed_input.wav"),
        "gated_output": str(out),
    }
    (demo / "gate_demo_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
