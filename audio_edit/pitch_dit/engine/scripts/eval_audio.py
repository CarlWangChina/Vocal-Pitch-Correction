#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""pitch_dit 推理/评估: 单首歌 → 修好音频 + 客观指标。

输入: 制备好的目录 <work>/<sid>/{ori48k.wav, flat48k.wav, f0.npy, conf.npy}
输出: <out>/<sid>/{fixed.wav, fixed_lat.npy, metrics.json}

流程: VAE 编码 flat48k → flat_latent; f0/conf → f0_pack(31ch@25Hz);
      PitchDiT.sample() 滑窗 (win=600 帧/24s, overlap=100, 与训练窗口一致,
      避免 F0Adapter pos 表 4096 上限) 出修好 latent → VAE decode_chunked
      → notch(250,500) 去载波 → 48k 立体声 wav。
指标: mel 余弦 (vs ori), f0 音准 (cents 误差 vs ori 的 f0.npy), voiced 率。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ENGINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ENGINE / "scripts"))
sys.path.insert(0, str(ENGINE))
sys.path.insert(0, "/data/nfs/xiaoyu/audio_edit/audio_align_ace")

SR = 48000
LAT_HZ = 25
DOWNSAMPLE = 1920


def load_cfg(path: str):
    import yaml
    return yaml.safe_load(open(path))


def build_model(cfg_path: str, ckpt: str, dev: str):
    import torch
    from pitchdit.dit_wrapper import PitchDiT, PitchDiTConfig
    conf = load_cfg(cfg_path)
    mc, tc = conf["model"], conf["train"]
    cfg = PitchDiTConfig(
        turbo_dir=mc["turbo_dir"], d_model=mc["d_model"], n_layers=mc["n_layers"],
        patch_size=mc["patch_size"], latent_dim=mc["latent_dim"], ctx_ch=mc["ctx_ch"],
        enc_dim=mc["enc_dim"], f0_pack_ch=mc.get("f0_pack_ch", 31),
        p_flat_drop=0.0, p_f0_null=0.0,
    )
    model = PitchDiT(cfg)
    model.load_turbo_decoder(mc["turbo_dir"])
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    st = ck["model"] if "model" in ck else ck
    model.load_state_dict(st, strict=True)
    model = model.to(dev).eval()
    return model, cfg


def windowed_sample(model, flat, pack, mask, dev, win=600, ovl=100, steps=8, seed=0):
    """flat (T,64) pack (T,31) mask (T,) numpy → fixed (T,64) numpy (fp32)."""
    import torch
    T = flat.shape[0]
    f = torch.from_numpy(flat.astype(np.float32)).to(dev)
    p = torch.from_numpy(pack.astype(np.float32)).to(dev)
    m = torch.from_numpy(mask.astype(np.float32)).to(dev)
    if T <= win:
        out = model.sample(f[None], p[None], m[None], steps=steps, seed=seed)
        return out[0].float().cpu().numpy()

    hop = win - ovl
    acc = np.zeros((T, 64), dtype=np.float64)
    wsum = np.zeros((T, 1), dtype=np.float64)
    edge_w = np.linspace(0.05, 1.0, ovl, dtype=np.float64)
    pos = 0
    while pos < T:
        s = min(pos, T - win)
        e = s + win
        out = model.sample(f[None, s:e], p[None, s:e], m[None, s:e],
                           steps=steps, seed=seed)
        o = out[0].float().cpu().numpy().astype(np.float64)
        w = np.ones(win, dtype=np.float64)
        if s > 0:
            w[:ovl] = edge_w
        if e < T:
            w[-ovl:] = edge_w[::-1]
        acc[s:e] += o * w[:, None]
        wsum[s:e] += w[:, None]
        if e >= T:
            break
        pos += hop
    return (acc / np.maximum(wsum, 1e-8)).astype(np.float32)


def mel_cos(a: np.ndarray, b: np.ndarray) -> float:
    import librosa
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    ma = librosa.feature.melspectrogram(y=a, sr=SR, n_fft=2048, hop_length=512, n_mels=80, fmax=SR // 2)
    mb = librosa.feature.melspectrogram(y=b, sr=SR, n_fft=2048, hop_length=512, n_mels=80, fmax=SR // 2)
    la = np.log1p(ma * 1000.0).ravel()
    lb = np.log1p(mb * 1000.0).ravel()
    return float(np.dot(la, lb) / (np.linalg.norm(la) * np.linalg.norm(lb) + 1e-12))


def f0_metrics(pred_wav48: np.ndarray, ref_f0: np.ndarray, ref_conf: np.ndarray):
    """pred wav 的 f0 vs ref f0(100Hz) → voiced 率/cents 中位绝对误差/八度错率。"""
    from make_flat_mel import extract_f0_conf
    f_pred, c_pred = extract_f0_conf(pred_wav48, SR)
    n = min(len(f_pred), len(ref_f0))
    fp, cp = f_pred[:n], c_pred[:n]
    fr, cr = ref_f0[:n], ref_conf[:n]
    both = (fp > 0) & (fr > 0) & (cp > 0) & (cr > 0)
    out = {"voiced_frac_pred": float((fp > 0).mean()),
           "voiced_frac_ref": float((fr > 0).mean()),
           "voiced_coverage_of_ref": float((cp[cr > 0] > 0).mean()) if (cr > 0).any() else 0.0}
    if both.sum() > 10:
        cents = 1200.0 * np.log2(fp[both] / fr[both])
        out["cents_abs_median"] = float(np.median(np.abs(cents)))
        out["cents_abs_p90"] = float(np.percentile(np.abs(cents), 90))
        out["octave_err_frac"] = float((np.abs(np.abs(cents) - 1200.0) < 100.0).mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--work", required=True, help="batch1 数据目录 (含 <sid>/...)")
    ap.add_argument("--sid", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-wav", action="store_true")
    ap.add_argument("--no-metrics", action="store_true")
    args = ap.parse_args()

    import torch
    import soundfile as sf
    import vae_fsq
    from pitchdit.f0_features import f0_pack_from_f0
    from preencode_song import encode_long

    dev = f"cuda:{args.gpu}"
    d = Path(args.work) / args.sid
    outd = Path(args.out_dir) / args.sid
    outd.mkdir(parents=True, exist_ok=True)

    f0 = np.load(d / "f0.npy"); conf = np.load(d / "conf.npy")
    ori, sr = sf.read(d / "ori48k.wav", dtype="float32")
    flat, _ = sf.read(d / "flat48k.wav", dtype="float32")
    assert sr == SR, f"need 48k, got {sr}"

    vae_fsq.VADIR = load_cfg(args.config)["model"]["vae_dir"]
    vae = vae_fsq.load_vae(device=dev, dtype="float32")
    with torch.no_grad():
        flat_lat = encode_long(vae, vae_fsq, flat)  # (T,64)

    T = min(len(flat_lat), len(f0))
    pack25 = f0_pack_from_f0(f0[:T], conf[:T])
    mask25 = (conf[:T] > 0).astype(np.float32)
    if len(mask25) % 4:
        mask25 = np.concatenate([mask25, np.zeros(4 - len(mask25) % 4, np.float32)])
    mask25 = mask25.reshape(-1, 4).mean(axis=1)
    T25 = min(len(flat_lat), len(pack25), len(mask25))
    flat_lat = flat_lat[:T25]; pack25 = pack25[:T25]; mask25 = mask25[:T25]

    model, cfg = build_model(args.config, args.ckpt, dev)
    fixed = windowed_sample(model, flat_lat, pack25, mask25, dev,
                            steps=args.steps, seed=args.seed)
    np.save(outd / "fixed_lat.npy", fixed.astype(np.float32))

    with torch.no_grad():
        wav = vae_fsq.decode_chunked(torch.from_numpy(fixed), vae)  # [2,S] cpu
        wav = vae_fsq.notch_filter(wav, freqs=(250.0, 500.0))
    wav_np = wav.numpy().T.astype(np.float32)  # [S,2]
    if args.save_wav:
        sf.write(outd / "fixed.wav", wav_np, SR, subtype="FLOAT")

    res = {"sid": args.sid, "T25": int(T25), "dur_s": round(len(ori) / SR, 1)}
    if not args.no_metrics:
        mono_fixed = wav_np.mean(axis=1)
        res["mel_cos_fixed_vs_ori"] = mel_cos(mono_fixed, ori)
        res["mel_cos_flat_vs_ori"] = mel_cos(flat, ori)
        res.update(f0_metrics(mono_fixed, f0, conf))
        res["rms_fixed"] = float(np.sqrt((mono_fixed ** 2).mean()))
        res["rms_ori"] = float(np.sqrt((ori ** 2).mean()))
    (outd / "metrics.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
