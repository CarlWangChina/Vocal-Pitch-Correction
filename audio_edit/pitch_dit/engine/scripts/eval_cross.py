#!/usr/bin/env python3
"""交叉 f0 诊断: 条件是 A 的 flat 音频, f0_pack 换成 B 的 → 输出音高跟谁?
回答: 模型输出的音高到底由 f0_pack 驱动还是被 flat 条件拉回。
"""
from __future__ import annotations
import sys, json
from pathlib import Path
import numpy as np

ENGINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ENGINE)); sys.path.insert(0, str(ENGINE / "scripts"))
import torch

SR = 48000


def main():
    from eval_audio import build_model, load_cfg, mel_cos
    from make_flat_mel import extract_f0_conf
    import vae_fsq
    sidA, sidB = sys.argv[1], sys.argv[2]
    dev = "cuda:0"
    cfgp = str(ENGINE / "configs/pitchdit_b1_eval.yaml")
    cfg = load_cfg(cfgp)
    root = Path(cfg["data"]["root"])
    T = 600

    def load(sid):
        z = np.load(root / sid / "pair.npz")
        return (torch.from_numpy(z["flat_latent"][:T].astype(np.float32)).to(dev)[None],
                torch.from_numpy(z["f0_pack"][:T].astype(np.float32)).to(dev)[None],
                torch.from_numpy(z["chunk_mask"][:T].astype(np.float32)).to(dev)[None],
                np.load(root / sid / "f0.npy")[: T * 4 * 100 // 25])

    flatA, packA, maskA, f0A = load(sidA)
    flatB, packB, maskB, f0B = load(sidB)
    model, _ = build_model(cfgp, str(ENGINE / "runs/pitchdit_b2/best.pt"), dev)
    lats = {}
    with torch.no_grad():
        lats["A_flat_A_f0"] = model.sample(flatA, packA, maskA, seed=0)[0].cpu().numpy()
        lats["A_flat_B_f0"] = model.sample(flatA, packB, maskA, seed=0)[0].cpu().numpy()
        lats["A_flat_f0zero"] = model.sample(flatA, torch.zeros_like(packA), maskA, seed=0)[0].cpu().numpy()
    del model; torch.cuda.empty_cache()

    vae_fsq.VADIR = cfg["model"]["vae_dir"]
    vae = vae_fsq.load_vae(device=dev, dtype="float32")
    for tag, lat in lats.items():
        with torch.no_grad():
            w = vae_fsq.decode_chunked(torch.from_numpy(lat), vae, chunk_frames=200, halo_frames=25)
            w = vae_fsq.notch_filter(w, freqs=(250.0, 500.0))
        mono = w.numpy().T.mean(1).astype(np.float32)
        fp, cp = extract_f0_conf(mono, SR)
        out = {"tag": tag}
        for name, fr in [("f0A", f0A), ("f0B", f0B)]:
            n = min(len(fp), len(fr))
            b = (fp[:n] > 0) & (fr[:n] > 0)
            if b.sum() > 10:
                c = np.abs(1200 * np.log2(fp[:n][b] / fr[:n][b]))
                out[f"cents_vs_{name}"] = round(float(np.median(c)), 1)
        out["voiced"] = round(float((fp > 0).mean()), 3)
        out["f0_med_out"] = round(float(np.median(fp[fp > 0])), 1) if (fp > 0).any() else None
        print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
