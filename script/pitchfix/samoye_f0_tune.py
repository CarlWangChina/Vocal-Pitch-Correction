#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""samoye SVC 修音: 提取干声的 ppg/vec/f0, 按逐帧半音曲线改写 f0, 再重新合成。

用法(服务器 audio_edit 环境):
  CUDA_VISIBLE_DEVICES=2 python samoye_f0_tune.py \
      --audio in.wav --shift shift.txt --out out.wav --gpu 0

shift.txt: 每行一个半音偏移(10ms 一帧, 与 f0 帧率一致); 也接受 "时间,半音" 两列。
f0curve.txt: 每行一个绝对 f0(Hz, 10ms 一帧); <=0 表示该帧保留原 f0(未覆盖段)。
一次加载模型后可以处理多个任务(--jobs jobs.json), 免得每个文件重复加载 20s。
"""
import argparse
import json
import logging
import os
import sys

import numpy as np
import torch
from omegaconf import OmegaConf
from scipy.io.wavfile import write as write_wav

SAMOYE_DIR = os.environ.get("SAMOYE_DIR", str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/samoye")
if SAMOYE_DIR not in sys.path:
    sys.path.insert(0, SAMOYE_DIR)

from vits.models import SynthesizerInfer          # noqa: E402
from pitch import inference as pitch_inference    # noqa: E402
from hubert import inference as hubert_inference  # noqa: E402
from whisper_svc import inference as whisper_inference  # noqa: E402
from whisper_svc import audio as whisper_audio    # noqa: E402

log = logging.getLogger("samoye_f0_tune")
DEVICE = None


def load_svc_model(checkpoint_path, model):
    assert os.path.isfile(checkpoint_path), f"svc checkpoint 不存在: {checkpoint_path}"
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    saved = ckpt["model_g"]
    new_state = {}
    for k, v in model.state_dict().items():
        try:
            new_state[k] = saved[k]
        except Exception:
            log.warning("%s 不在 checkpoint 中, 使用初始化权重", k)
            new_state[k] = v
    model.load_state_dict(new_state)
    return model


def extract_ppg(whisper_model, wav_path):
    audio = whisper_audio.load_audio(wav_path)
    audln = audio.shape[0]
    ppg_a = []
    idx_s = 0
    chunk = 15 * 16000
    while (idx_s + chunk < audln):
        short = audio[idx_s: idx_s + chunk]
        idx_s += chunk
        ppgln = chunk // 320
        mel = whisper_audio.log_mel_spectrogram(short).to(DEVICE)
        if DEVICE.type != "cpu":
            mel = mel.half()
        with torch.no_grad():
            mel = mel + torch.randn_like(mel) * 0.1
            ppg = whisper_model.encoder(mel.unsqueeze(0))
            ppg = ppg.view(-1, ppg.shape[-1]).data.cpu().float().numpy()
            ppg_a.extend(ppg[:ppgln])
    if idx_s < audln:
        short = audio[idx_s: audln]
        ppgln = (audln - idx_s) // 320
        mel = whisper_audio.log_mel_spectrogram(short).to(DEVICE)
        if DEVICE.type != "cpu":
            mel = mel.half()
        with torch.no_grad():
            mel = mel + torch.randn_like(mel) * 0.1
            ppg = whisper_model.encoder(mel.unsqueeze(0))
            ppg = ppg.view(-1, ppg.shape[-1]).data.cpu().float().numpy()
            ppg_a.extend(ppg[:ppgln])
    return np.asarray(ppg_a, dtype=np.float32)


def extract_vec(hubert_model, wav_path):
    audio = hubert_inference.load_audio(wav_path)
    audln = audio.shape[0]
    vec_a = []
    idx_s = 0
    chunk = 20 * 16000
    while (idx_s + chunk < audln):
        feats = audio[idx_s: idx_s + chunk]
        idx_s += chunk
        feats = torch.from_numpy(feats).to(DEVICE)[None, None, :]
        if DEVICE.type != "cpu":
            feats = feats.half()
        with torch.no_grad():
            vec = hubert_model.units(feats)
            vec = vec.view(-1, vec.shape[-1]).data.cpu().float().numpy()
            vec_a.extend(vec)
    if idx_s < audln:
        feats = audio[idx_s: audln]
        feats = torch.from_numpy(feats).to(DEVICE)[None, None, :]
        if DEVICE.type != "cpu":
            feats = feats.half()
        with torch.no_grad():
            vec = hubert_model.units(feats)
            vec = vec.view(-1, vec.shape[-1]).data.cpu().float().numpy()
            vec_a.extend(vec)
    return np.asarray(vec_a, dtype=np.float32)


def extract_pitch(wav_path):
    """samoye 的 crepe f0(100 帧/秒, 0=清音); 噪声 0.001 不要删。"""
    f0 = pitch_inference.compute_f0_sing(wav_path, str(DEVICE))
    return np.asarray(f0, dtype=np.float32).reshape(-1)


def svc_infer(model, spk_wav_path, pit, ppg, vec, hp, device):
    len_min = min(pit.size()[0], vec.size()[0], ppg.size()[0])
    pit = pit[:len_min]
    vec = vec[:len_min, :]
    ppg = ppg[:len_min, :]
    with torch.no_grad():
        source = model.pitch2source(pit.unsqueeze(0).to(device))
        hop_size = hp.data.hop_length
        all_frame = len_min
        hop_frame = 10
        out_chunk = 2500
        out_index = 0
        out_audio = []
        while out_index < all_frame:
            if out_index == 0:
                cut_s, cut_s_out = 0, 0
            else:
                cut_s, cut_s_out = out_index - hop_frame, hop_frame * hop_size
            if out_index + out_chunk + hop_frame > all_frame:
                cut_e, cut_e_out = all_frame, -1
            else:
                cut_e, cut_e_out = out_index + out_chunk + hop_frame, -1 * hop_frame * hop_size
            sub_ppg = ppg[cut_s:cut_e, :].unsqueeze(0).to(device)
            sub_vec = vec[cut_s:cut_e, :].unsqueeze(0).to(device)
            sub_pit = pit[cut_s:cut_e].unsqueeze(0).to(device)
            sub_len = torch.LongTensor([cut_e - cut_s]).to(device)
            sub_har = source[:, :, cut_s * hop_size: cut_e * hop_size].to(device)
            sub_out = model.inference(sub_ppg, sub_vec, sub_pit, spk_wav_path, sub_len, sub_har)
            sub_out = sub_out[0, 0].data.cpu().detach().numpy()[cut_s_out:cut_e_out]
            out_audio.extend(sub_out)
            out_index += out_chunk
    return np.asarray(out_audio)


def load_models(args):
    log.info("加载 svc 配置: %s", args.config)
    hp = OmegaConf.load(args.config)
    model = SynthesizerInfer(
        hp.data.filter_length // 2 + 1,
        hp.data.segment_size // hp.data.hop_length,
        hp,
        args.spk_encoder,
    )
    load_svc_model(args.model, model)
    model.eval()
    model.to(DEVICE)
    log.info("加载 whisper: %s", args.whisper_ckpt)
    whisper_model = whisper_inference.load_model(args.whisper_ckpt, str(DEVICE))
    log.info("加载 hubert: %s", args.hubert_ckpt)
    hubert_model = hubert_inference.load_model(args.hubert_ckpt, str(DEVICE))
    log.info("模型加载完成, device=%s", DEVICE)
    return {"hp": hp, "model": model, "whisper": whisper_model, "hubert": hubert_model}


def load_shift(path):
    """一行一个半音; 两列时取最后一列。"""
    if path.endswith(".npy"):
        s = np.load(path).astype(np.float64).reshape(-1)
    else:
        arr = np.loadtxt(path, dtype=np.float64, ndmin=2)
        s = arr[:, -1].reshape(-1)
    if s.size == 0:
        raise RuntimeError(f"偏移曲线为空: {path}")
    return s


def process(job, models):
    audio = job["audio"]
    out = job["out"]
    spk = job.get("spk") or audio

    f0 = extract_pitch(audio)
    if f0.size == 0:
        raise RuntimeError(f"f0 为空: {audio}")
    if job.get("f0curve"):
        # 绝对 f0 覆盖: 每行一个 Hz, <=0 表示保留原 f0(未覆盖的时间段)
        curve = load_shift(job["f0curve"])
        if curve.size != f0.size:
            xi = np.linspace(0.0, 1.0, f0.size)
            curve = np.interp(xi, np.linspace(0.0, 1.0, curve.size), curve)
        pit = np.where(curve > 0, curve, f0).astype(np.float64)
    else:
        shift = load_shift(job["shift"])
        # 曲线与 f0 都是 10ms/帧; 长度差 1~2 帧时按时间比例插值对齐
        if shift.size != f0.size:
            xi = np.linspace(0.0, 1.0, f0.size)
            s = np.interp(xi, np.linspace(0.0, 1.0, shift.size), shift)
        else:
            s = shift
        pit = f0.astype(np.float64) * np.power(2.0, s / 12.0)

    ppg_raw = extract_ppg(models["whisper"], audio)
    vec_raw = extract_vec(models["hubert"], audio)
    ppg = torch.FloatTensor(np.repeat(ppg_raw, 2, 0))
    vec = torch.FloatTensor(np.repeat(vec_raw, 2, 0))
    pit = torch.FloatTensor(pit.astype(np.float32))

    pcm = svc_infer(models["model"], [spk], pit, ppg, vec, models["hp"], DEVICE)
    pcm = np.clip(pcm, -1.0, 1.0)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    tmp = out + ".tmp.wav"
    write_wav(tmp, models["hp"].data.sampling_rate, (pcm * 32767.0).astype(np.int16))
    os.replace(tmp, out)
    log.info("完成: %s -> %s (%.2fs)", audio, out, len(pcm) / models["hp"].data.sampling_rate)


def main():
    global DEVICE
    ap = argparse.ArgumentParser(description="samoye 逐帧 f0 修音")
    ap.add_argument("--audio")
    ap.add_argument("--shift")
    ap.add_argument("--f0curve", help="绝对 f0 曲线(Hz/10ms); <=0 = 保留原 f0")
    ap.add_argument("--out")
    ap.add_argument("--spk", help="音色参考(默认用 audio 自己)")
    ap.add_argument("--jobs", help="JSON 数组: [{audio, shift, out, spk?}]")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--config", default=os.path.join(SAMOYE_DIR, "configs", "sovits_spk_1700h.yaml"))
    ap.add_argument("--model", default=os.path.join(SAMOYE_DIR, "vits_pretrain", "sovits_spk_1700h_0020.pt"))
    ap.add_argument("--whisper-ckpt", default=os.path.join(SAMOYE_DIR, "whisper_pretrain", "large-v2.pt"))
    ap.add_argument("--hubert-ckpt", default=os.path.join(SAMOYE_DIR, "hubert_pretrain", "hubert-soft-0d54a1f4.pt"))
    ap.add_argument("--spk-encoder", default="inner")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                        datefmt="%H:%M:%S")
    if not torch.cuda.is_available():
        raise RuntimeError("未检测到 CUDA")
    DEVICE = torch.device(f"cuda:{args.gpu}")
    log.info("device=%s", DEVICE)

    if args.jobs:
        with open(args.jobs, encoding="utf-8") as f:
            jobs = json.load(f)
    else:
        if not (args.audio and args.out and (args.shift or args.f0curve)):
            ap.error("需要 --jobs 或 --audio/--f0curve(--shift)/--out")
        jobs = [{"audio": args.audio, "shift": args.shift, "f0curve": args.f0curve,
                 "out": args.out, "spk": args.spk}]

    models = load_models(args)
    for k, job in enumerate(jobs, 1):
        log.info("[%d/%d] %s", k, len(jobs), job["audio"])
        process(job, models)
    log.info("全部完成")


if __name__ == "__main__":
    main()
