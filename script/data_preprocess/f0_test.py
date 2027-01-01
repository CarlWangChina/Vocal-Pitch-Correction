#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用 transformer 预测 f0 + outtune 的 whisper/hubert + outtune 音色, samoye 重建。
隔离验证 transformer f0 输出是否正常(绕过 mel 头)。"""
import os
import argparse, os, subprocess, sys, tempfile
from types import SimpleNamespace
import numpy as np
import torch
from scipy.io.wavfile import write as write_wav

ROOT = str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + ""
SCRIPT_DIR = ROOT + "/script/data_preprocess"
sys.path.insert(0, SCRIPT_DIR)
import audio_convert as ac

SAMOYE_DIR = ROOT + "/samoye"
SR16 = 16000


def decode_audio(src, sr, ffmpeg="ffmpeg"):
    cmd = [ffmpeg, "-v", "error", "-i", str(src), "-vn",
           "-ac", "1", "-ar", str(sr), "-f", "f32le", "-acodec", "pcm_f32le", "-"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg 解码失败({src}): {proc.stderr.decode(errors=replace)[-400:]}")
    wav = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    return np.clip(wav, -1.0, 1.0)


def leading_silence_seconds(wav_ts, wav_ot, sr, thr=1e-3):
    n = min(len(wav_ts), len(wav_ot))
    if n < sr:
        return 0.0
    n_sec = n // sr
    ts = wav_ts[: n_sec * sr].reshape(n_sec, sr)
    ot = wav_ot[: n_sec * sr].reshape(n_sec, sr)
    rms = np.maximum(np.sqrt(np.mean(ts ** 2, axis=1)), np.sqrt(np.mean(ot ** 2, axis=1)))
    has_sound = rms >= thr
    if not has_sound.any():
        return 0.0
    return float(int(np.argmax(has_sound)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, default=2)
    p.add_argument("--ids", type=str, default="181950,188067,200070")
    p.add_argument("--outtune-dir", default=ROOT + "/data/audio_outtune")
    p.add_argument("--timeshift-dir", default=ROOT + "/data/audio_timeshift")
    p.add_argument("--f0-dir", default=ROOT + "/test_output/audio_align_mel/115000")
    p.add_argument("--out-dir", default=ROOT + "/test_output/audio_align_mel/115000/vocoded_f0_test")
    p.add_argument("--max-seconds", type=float, default=15.0)
    args = p.parse_args()

    ac.DEVICE = torch.device(f"cuda:{args.gpu}")
    DEVICE = ac.DEVICE

    model_args = SimpleNamespace(
        config=os.path.join(SAMOYE_DIR, "configs", "sovits_spk_1700h.yaml"),
        model=os.path.join(SAMOYE_DIR, "vits_pretrain", "sovits_spk_1700h_0020.pt"),
        whisper_ckpt=os.path.join(SAMOYE_DIR, "whisper_pretrain", "large-v2.pt"),
        hubert_ckpt=os.path.join(SAMOYE_DIR, "hubert_pretrain", "hubert-soft-0d54a1f4.pt"),
        spk_encoder="inner",
    )
    models = ac.load_models(model_args)
    hp = models["hp"]

    ids = args.ids.split(",")
    os.makedirs(args.out_dir, exist_ok=True)
    for sid in ids:
        ot = os.path.join(args.outtune_dir, sid + ".m4a")
        ts = os.path.join(args.timeshift_dir, sid + ".m4a")
        f0_path = os.path.join(args.f0_dir, sid + "_f0.npy")
        if not (os.path.exists(ot) and os.path.exists(ts) and os.path.exists(f0_path)):
            print(f"缺文件: {sid}", flush=True); continue

        wav16_ts = decode_audio(ts, SR16)
        wav16_ot = decode_audio(ot, SR16)
        trim_s = leading_silence_seconds(wav16_ts, wav16_ot, SR16)
        if trim_s > 0:
            wav16_ot = wav16_ot[int(trim_s * SR16):]
        if args.max_seconds > 0:
            wav16_ot = wav16_ot[: int(args.max_seconds * SR16)]

        fd, tmp = tempfile.mkstemp(suffix=".wav", dir="/tmp")
        os.close(fd)
        write_wav(tmp, SR16, (np.clip(wav16_ot, -1, 1) * 32767).astype(np.int16))

        ppg_raw = ac.extract_ppg(models["whisper"], tmp)
        vec_raw = ac.extract_vec(models["hubert"], tmp)
        f0_100 = np.load(f0_path).astype(np.float32)
        ppg = torch.FloatTensor(np.repeat(ppg_raw, 2, 0))
        vec = torch.FloatTensor(np.repeat(vec_raw, 2, 0))
        pit = torch.FloatTensor(f0_100)
        out_audio = ac.svc_infer(models["model"], [tmp], pit, ppg, vec, hp, DEVICE)
        os.remove(tmp)

        pcm = np.clip(out_audio, -1.0, 1.0)
        pcm = (pcm * 32767.0).astype(np.int16)
        out_wav = os.path.join(args.out_dir, sid + ".wav")
        write_wav(out_wav, hp.data.sampling_rate, pcm)
        print(f"{sid}: trim={trim_s:.2f}s out={len(pcm)/hp.data.sampling_rate:.2f}s -> {out_wav}", flush=True)
    print("全部完成", flush=True)


if __name__ == "__main__":
    main()
