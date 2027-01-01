#!/usr/bin/env python3
"""诊断6: 单窗(600帧=24s) 采样方案 × 真实音高指标（VAE 解码 → fastyin f0）。

顺序: 先用模型算全部候选 latent (小显存) → 释放模型 → 加载 VAE 解码 (避免两者同驻 OOM)。
"""
from __future__ import annotations
import sys, json
from pathlib import Path
import numpy as np

ENGINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ENGINE))
sys.path.insert(0, str(ENGINE / "scripts"))
sys.path.insert(0, "/data/nfs/xiaoyu/audio_edit/audio_align_ace")

import torch

SR = 48000
W = 600


def cmp_f0(pred_f0, ref_f0, tag):
    n = min(len(pred_f0), len(ref_f0))
    fp, fr = pred_f0[:n], ref_f0[:n]
    both = (fp > 0) & (fr > 0)
    out = {"tag": tag, "voiced_pred": round(float((fp > 0).mean()), 3),
           "voiced_ref": round(float((fr > 0).mean()), 3)}
    if both.sum() > 10:
        c = 1200 * np.log2(fp[both] / fr[both])
        out.update({"cents_med": round(float(np.median(np.abs(c))), 1),
                    "cents_p90": round(float(np.percentile(np.abs(c), 90)), 1),
                    "oct_err": round(float((np.abs(np.abs(c) - 1200) < 100).mean()), 3)})
    print(json.dumps(out), flush=True)


def x0hat(model, xt, t, flat, pack, mask, dev):
    tt = torch.full((xt.shape[0],), float(t), device=dev)
    v = model(xt, tt, flat, pack, mask)
    return xt - float(t) * v


def main():
    from eval_audio import build_model, load_cfg
    sid = sys.argv[1] if len(sys.argv) > 1 else "17_69_176954"
    dev = "cuda:0"
    cfgp = str(ENGINE / "configs/pitchdit_batch1.yaml")
    root = Path(load_cfg(cfgp)["data"]["root"])
    z = np.load(root / sid / "pair.npz")
    f0 = np.load(root / sid / "f0.npy")[: int(W * 4)]
    flat = torch.from_numpy(z["flat_latent"][:W]).to(dev)[None]
    ori = torch.from_numpy(z["ori_latent"][:W]).to(dev)[None]
    pack = torch.from_numpy(z["f0_pack"][:W]).to(dev)[None]
    mask = torch.from_numpy(z["chunk_mask"][:W]).to(dev)[None]

    model, _ = build_model(cfgp, str(ENGINE / "runs/pitchdit_b2/best.pt"), dev)
    g = torch.Generator(device=dev).manual_seed(0)
    noise = torch.randn(flat.shape, generator=g, device=dev)

    variants = {}
    with torch.no_grad():
        variants["flat_rt"] = flat[0].float().cpu().numpy().copy()
        variants["ori_rt"] = ori[0].float().cpu().numpy().copy()
        variants["turbo8"] = model.sample(flat, pack, mask, seed=0)[0].float().cpu().numpy()
        variants["x0hat_t0.8"] = x0hat(model, 0.8 * noise + 0.2 * flat, 0.8, flat, pack, mask, dev)[0].float().cpu().numpy()
        variants["x0hat_t0.6"] = x0hat(model, 0.6 * noise + 0.4 * flat, 0.6, flat, pack, mask, dev)[0].float().cpu().numpy()
        acc = 0
        for k in range(4):
            nk = torch.randn(flat.shape, device=dev)
            acc = acc + x0hat(model, 0.8 * nk + 0.2 * flat, 0.8, flat, pack, mask, dev)
        variants["avg4_t0.8"] = (acc / 4)[0].float().cpu().numpy()
        variants["x0hat_t0.8_f0zero"] = x0hat(model, 0.8 * noise + 0.2 * flat, 0.8, flat,
                                              torch.zeros_like(pack), mask, dev)[0].float().cpu().numpy()
    del model
    torch.cuda.empty_cache()

    import vae_fsq
    from make_flat_mel import extract_f0_conf
    vae_fsq.VADIR = load_cfg(cfgp)["model"]["vae_dir"]
    vae = vae_fsq.load_vae(device=dev, dtype="float32")
    for tag, lat in variants.items():
        with torch.no_grad():
            w = vae_fsq.decode_chunked(torch.from_numpy(lat), vae, chunk_frames=200, halo_frames=25)
            w = vae_fsq.notch_filter(w, freqs=(250.0, 500.0))
            mono = w.numpy().T.mean(axis=1).astype(np.float32)
        fp, _ = extract_f0_conf(mono, SR)
        cmp_f0(fp, f0, tag)
        del w, mono
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
