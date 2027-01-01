#!/usr/bin/env python3
"""评估脚本 v2: 用与训练完全一致的窗口/掩码逻辑 + 输出对照 wav。

改动要点（相对 eval_audio.py）:
  - 只取 1 个 600 帧窗口（24s），和训练时同一窗口逻辑（T>win 时 val 取 start=0）
  - 不是整曲滑窗（F0Adapter pos 表 4096 帧上限内也够，但训练只见过 600 帧窗口）
  - 对照: ori_rt / flat_rt / flat_w 都在同一个窗口上
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np

ENGINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ENGINE / "scripts"))
sys.path.insert(0, str(ENGINE))
sys.path.insert(0, "/data/nfs/xiaoyu/audio_edit/audio_align_ace")

SR = 48000
LAT_HZ = 25
WIN = 600  # 帧 = 24s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sid", required=True)
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--ckpt", default="runs/pitchdit_b2/best.pt")
    ap.add_argument("--config", default="configs/pitchdit_b1_eval.yaml")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--save-wav", action="store_true")
    args = ap.parse_args()

    import torch, soundfile as sf
    import vae_fsq
    from eval_audio import build_model, load_cfg, mel_cos, f0_metrics

    dev = f"cuda:{args.gpu}"
    cfg = load_cfg(args.config)
    root = Path(cfg["data"]["root"]) / args.sid
    outd = Path(args.out); outd.mkdir(parents=True, exist_ok=True)

    z = np.load(root / "pair.npz")
    f0 = np.load(root / "f0.npy"); conf = np.load(root / "conf.npy")
    ori_w, _ = sf.read(root / "ori48k.wav", dtype="float32")
    flat_w, _ = sf.read(root / "flat48k.wav", dtype="float32")

    T = min(len(z["ori_latent"]), len(z["flat_latent"]), len(z["f0_pack"]), len(z["chunk_mask"]))
    s = 0 if T <= WIN else 0          # val 侧 start=0（与 dataset 的 val 分支一致）
    e = min(s + WIN, T)
    flat = z["flat_latent"][s:e]; ori = z["ori_latent"][s:e]
    pack = z["f0_pack"][s:e]; mask = z["chunk_mask"][s:e]

    # 模型
    model, _ = build_model(args.config, args.ckpt, dev)
    with torch.no_grad():
        ft = torch.from_numpy(flat.astype(np.float32)).to(dev)[None]
        pt = torch.from_numpy(pack.astype(np.float32)).to(dev)[None]
        mt = torch.from_numpy(mask.astype(np.float32)).to(dev)[None]
        fixed = model.sample(ft, pt, mt, seed=0)[0].float().cpu().numpy()
    del model; torch.cuda.empty_cache()

    vae_fsq.VADIR = cfg["model"]["vae_dir"]
    vae = vae_fsq.load_vae(device=dev, dtype="float32")

    def dec(lat):
        with torch.no_grad():
            w = vae_fsq.decode_chunked(torch.from_numpy(lat.astype(np.float32)), vae)
            w = vae_fsq.notch_filter(w, freqs=(250.0, 500.0))
        return w.numpy().T.astype(np.float32)  # [S,2]

    fixed_w = dec(fixed)
    flat_rt_w = dec(flat)
    ori_rt_w = dec(ori)
    del vae; torch.cuda.empty_cache()

    n_s = e * 1920
    res = {"sid": args.sid, "T": int(e), "dur_s": round(n_s / SR, 1)}
    res["mel_cos"] = {
        "fixed_vs_ori": round(mel_cos(fixed_w.mean(1), ori_w[:n_s]), 4),
        "flat_vs_ori": round(mel_cos(flat_w[:n_s], ori_w[:n_s]), 4),
        "flatrt_vs_ori": round(mel_cos(flat_rt_w.mean(1), ori_w[:n_s]), 4),
        "orirt_vs_ori": round(mel_cos(ori_rt_w.mean(1), ori_w[:n_s]), 4),
    }
    f0s = f0[: int(e * 4 * 100 / LAT_HZ)]
    cf = conf[: int(e * 4 * 100 / LAT_HZ)]
    res["f0"] = {}
    for tag, w in [("fixed", fixed_w.mean(1)), ("flat_rt", flat_rt_w.mean(1)),
                   ("flat_w", flat_w[:n_s]), ("ori_rt", ori_rt_w.mean(1))]:
        m = f0_metrics(w, f0s, cf)
        res["f0"][tag] = {k: round(v, 3) if isinstance(v, float) else v for k, v in m.items()}
    (outd / "metrics.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))

    if args.save_wav:
        sf.write(outd / "fixed.wav", fixed_w, SR, subtype="FLOAT")
        sf.write(outd / "flat.wav", flat_w[:n_s], SR, subtype="FLOAT")
        sf.write(outd / "flat_rt.wav", flat_rt_w, SR, subtype="FLOAT")
        sf.write(outd / "ori.wav", ori_w[:n_s], SR, subtype="FLOAT")
        sf.write(outd / "ori_rt.wav", ori_rt_w, SR, subtype="FLOAT")


if __name__ == "__main__":
    main()
