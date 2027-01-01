#!/usr/bin/env python3
"""采样表对照（带解码指标）: turbo8 vs 覆盖训练 t 区间的几种表。"""
from __future__ import annotations
import sys, json
from pathlib import Path
import numpy as np

ENGINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ENGINE)); sys.path.insert(0, str(ENGINE / "scripts"))

import torch
from eval_audio import build_model, load_cfg

SR = 48000

TURBO8 = [1.0, 0.9545454545454546, 0.9, 0.8333333333333334, 0.75,
          0.6428571428571429, 0.5, 0.3]
SCHEDS = {
    "turbo8": TURBO8,
    "wide10": [0.95, 0.9, 0.85, 0.78, 0.7, 0.6, 0.5, 0.4, 0.25, 0.1],
    "mid9": [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.15, 0.05],
    "turbo14": list(np.interp(np.linspace(0, 1, 14),
                              np.linspace(0, 1, len(TURBO8)), TURBO8)),
    "wide6": [0.9, 0.75, 0.6, 0.45, 0.3, 0.1],
}


def main():
    import vae_fsq
    from make_flat_mel import extract_f0_conf
    from eval_audio import mel_cos

    sids = sys.argv[1].split(",")
    outroot = Path(sys.argv[2])
    outroot.mkdir(parents=True, exist_ok=True)
    dev = "cuda:0"
    cfgp = str(ENGINE / "configs/pitchdit_b1_eval.yaml")
    cfg = load_cfg(cfgp)
    root = Path(cfg["data"]["root"])
    model, _ = build_model(cfgp, str(ENGINE / "runs/pitchdit_b2/best.pt"), dev)

    lats = {}
    for sid in sids:
        z = np.load(root / sid / "pair.npz")
        T = min(len(z["ori_latent"]), 600)
        flat = torch.from_numpy(z["flat_latent"][:T].astype(np.float32)).to(dev)[None]
        pack = torch.from_numpy(z["f0_pack"][:T].astype(np.float32)).to(dev)[None]
        mask = torch.from_numpy(z["chunk_mask"][:T].astype(np.float32)).to(dev)[None]
        d = {}
        with torch.no_grad():
            for name, sched in SCHEDS.items():
                d[name] = model.sample(flat, pack, mask, t_schedule=sched, seed=0)[0].float().cpu().numpy()
        lats[sid] = (d, T)
        torch.cuda.empty_cache()
    del model; torch.cuda.empty_cache()

    vae_fsq.VADIR = cfg["model"]["vae_dir"]
    vae = vae_fsq.load_vae(device=dev, dtype="float32")
    outroot.mkdir(parents=True, exist_ok=True)
    for sid in sids:
        d, T = lats[sid]
        f0 = np.load(root / sid / "f0.npy")[: int(T * 4 * 100 / 25)]
        conf = np.load(root / sid / "conf.npy")[: int(T * 4 * 100 / 25)]
        import soundfile as sf
        ori_w, _ = sf.read(root / sid / "ori48k.wav", dtype="float32")
        ref = ori_w[: T * 1920]
        res = {}
        for name, lat in d.items():
            with torch.no_grad():
                w = vae_fsq.decode_chunked(torch.from_numpy(lat), vae, chunk_frames=200, halo_frames=25)
                w = vae_fsq.notch_filter(w, freqs=(250.0, 500.0))
            mono = w.numpy().T.mean(1).astype(np.float32)
            fp, cp = extract_f0_conf(mono, SR)
            n = min(len(fp), len(f0))
            b = (fp[:n] > 0) & (f0[:n] > 0)
            c = np.abs(1200 * np.log2(fp[:n][b] / f0[:n][b])) if b.sum() > 10 else None
            res[name] = {"mel_cos": round(mel_cos(mono, ref), 4),
                         "cents": round(float(np.median(c)), 1) if c is not None else None,
                         "oct": round(float((np.abs(c - 1200) < 100).mean()), 3) if c is not None else None,
                         "voiced_cov": round(float((cp[conf[:n] > 0] > 0).mean()), 3)}
            w_np = w.numpy().T.astype(np.float32) if hasattr(w, "numpy") else np.asarray(w, dtype=np.float32)
            sf.write(outroot / f"{sid}_{name}.wav", w_np, SR, subtype="FLOAT")
            torch.cuda.empty_cache()
        (outroot / f"{sid}_sched.json").write_text(json.dumps(res, indent=1))
        print(json.dumps({"sid": sid, "res": res}), flush=True)


if __name__ == "__main__":
    main()
