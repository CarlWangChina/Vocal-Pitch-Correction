#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""采样调度对照: 同一批 sid 上跑多种采样器 → latent MSE + (解码后) f0/mel 指标。

变体:
  turbo8          : 默认 turbo shift3 8 步 (从 t=1 起)
  x0hat_t{T}      : 单步 x0 = x_t - T*v, x_t = T*noise + (1-T)*flat
  x0hat_t{T}_avg{K}: K 个噪声平均
  ppi_t{T}_n{K}   : 预测-投影迭代 (x_t = T*noise + (1-T)*x0, 同一噪声)
用法: eval_sched.py --sids f1,f2 [--decode] [--out dir]
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np

ENGINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ENGINE))
sys.path.insert(0, str(ENGINE / "scripts"))

WIN = 600
SR = 48000


def x0hat(model, xt, t, flat, pack, mask, dev):
    tt = torch_full(xt.shape[0], t, dev)
    v = model(xt, tt, flat, pack, mask)
    return xt - float(t) * v


def torch_full(n, t, dev):
    import torch
    return torch.full((n,), float(t), device=dev)


def main():
    from eval_audio import build_model, load_cfg
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--sids", required=True)
    ap.add_argument("--config", default="configs/pitchdit_b1_eval.yaml")
    ap.add_argument("--ckpt", default="runs/pitchdit_b2/best.pt")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--decode", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    sids = [s.strip() for s in args.sids.split(",") if s.strip()]

    dev = f"cuda:{args.gpu}"
    cfg = load_cfg(args.config)
    root = Path(cfg["data"]["root"])
    model, _ = build_model(args.config, args.ckpt, dev)

    def variants(flat, pack, mask, g):
        noise = torch.randn(flat.shape, generator=g, device=dev)
        out = {}
        with torch.no_grad():
            out["turbo8"] = model.sample(flat, pack, mask, seed=0)[0]
            for T in [0.7, 0.8, 0.85, 0.9]:
                out[f"x0hat_t{T}"] = x0hat(model, T * noise + (1 - T) * flat, T, flat, pack, mask, dev)[0]
            for T in [0.8]:
                for K in [2, 4, 8]:
                    acc = 0
                    for k in range(K):
                        nk = torch.randn(flat.shape, device=dev)
                        acc = acc + x0hat(model, T * nk + (1 - T) * flat, T, flat, pack, mask, dev)
                    out[f"x0hat_t{T}_avg{K}"] = (acc / K)[0]
            # ppi 两步
            for T1, T2 in [(0.8, 0.6), (0.8, 0.5)]:
                x0 = x0hat(model, T1 * noise + (1 - T1) * flat, T1, flat, pack, mask, dev)
                x0b = x0hat(model, T2 * noise + (1 - T2) * x0, T2, flat, pack, mask, dev)
                out[f"ppi_{T1}_{T2}"] = x0b[0]
        return out

    latents = {}   # sid -> {variant: (T,64) numpy}
    rows = []
    for sid in sids:
        z = np.load(root / sid / "pair.npz")
        f0 = np.load(root / sid / "f0.npy")
        T = min(len(z["ori_latent"]), WIN)
        flat = torch.from_numpy(z["flat_latent"][:T].astype(np.float32)).to(dev)[None]
        ori = torch.from_numpy(z["ori_latent"][:T].astype(np.float32)).to(dev)[None]
        pack = torch.from_numpy(z["f0_pack"][:T].astype(np.float32)).to(dev)[None]
        mask = torch.from_numpy(z["chunk_mask"][:T].astype(np.float32)).to(dev)[None]
        g = torch.Generator(device=dev).manual_seed(0)
        vv = variants(flat, pack, mask, g)
        latents[sid] = {"flat": flat[0].float().cpu().numpy(),
                        "ori": ori[0].float().cpu().numpy(),
                        **{k: v.float().cpu().numpy() for k, v in vv.items()}}
        base = float(((flat - ori) ** 2).mean())
        for k, v in vv.items():
            mse = float(((v - ori) ** 2).mean())
            cos = float(torch.nn.functional.cosine_similarity(v.flatten(), ori.flatten(), dim=0))
            rows.append({"sid": sid, "variant": k, "mse": round(mse, 5),
                         "ratio": round(mse / base, 4), "cos": round(cos, 4)})
        print(json.dumps({"sid": sid, "T": T, "base_mse": round(base, 5)}), flush=True)
        torch.cuda.empty_cache()
    del model
    torch.cuda.empty_cache()

    # 汇总 latent
    names = [k for k in rows[0].keys() if k == "variant"] and list(dict.fromkeys(r["variant"] for r in rows))
    print("== latent summary ==")
    for k in names:
        rs = [r for r in rows if r["variant"] == k]
        print(json.dumps({"variant": k,
                          "mean_mse": round(float(np.mean([r["mse"] for r in rs])), 5),
                          "mean_ratio": round(float(np.mean([r["ratio"] for r in rs])), 4)}))

    if not args.decode:
        return
    import vae_fsq
    from make_flat_mel import extract_f0_conf
    from eval_audio import mel_cos
    import soundfile as sf
    vae_fsq.VADIR = cfg["model"]["vae_dir"]
    vae = vae_fsq.load_vae(device=dev, dtype="float32")
    outroot = Path(args.out or "/data/nfs/xiaoyu/audio_edit/pitch_dit/eval_sched")
    outroot.mkdir(parents=True, exist_ok=True)

    def dec(lat):
        with torch.no_grad():
            w = vae_fsq.decode_chunked(torch.from_numpy(lat.astype(np.float32)), vae,
                                       chunk_frames=200, halo_frames=25)
            w = vae_fsq.notch_filter(w, freqs=(250.0, 500.0))
        return w.numpy().T.astype(np.float32)

    for sid in sids:
        d = outroot / sid
        d.mkdir(parents=True, exist_ok=True)
        ori_w, _ = sf.read(root / sid / "ori48k.wav", dtype="float32")
        T = len(latents[sid]["ori"])
        f0 = np.load(root / sid / "f0.npy")[: int(T * 4 * 100 / 25)]
        conf = np.load(root / sid / "conf.npy")[: int(T * 4 * 100 / 25)]
        n_s = T * 1920
        ref_w = ori_w[:n_s]
        res = {}
        for k, lat in latents[sid].items():
            w = dec(lat)
            mono = w.mean(1)
            fp, cp = extract_f0_conf(mono, SR)
            nn = min(len(fp), len(f0))
            b = (fp[:nn] > 0) & (f0[:nn] > 0)
            cents = float(np.median(np.abs(1200 * np.log2(fp[:nn][b] / f0[:nn][b])))) if b.sum() > 10 else None
            octe = float((np.abs(np.abs(1200 * np.log2(fp[:nn][b] / f0[:nn][b])) - 1200) < 100).mean()) if b.sum() > 10 else None
            res[k] = {"mel_cos": round(mel_cos(mono, ref_w), 4),
                      "cents_med": round(cents, 1) if cents else None,
                      "oct_err": round(octe, 3) if octe else None,
                      "voiced_cov": round(float((cp[conf[:nn] > 0] > 0).mean()), 3) if (conf[:nn] > 0).any() else None}
            if k in ("turbo8", "x0hat_t0.8", "x0hat_t0.85", "x0hat_t0.9"):
                sf.write(d / f"{k}.wav", w, SR, subtype="FLOAT")
            torch.cuda.empty_cache()
        sf.write(d / "ori.wav", ref_w, SR, subtype="FLOAT")
        (d / "metrics.json").write_text(json.dumps(res, indent=1))
        print(json.dumps({"sid": sid, "res": res}), flush=True)


if __name__ == "__main__":
    main()
