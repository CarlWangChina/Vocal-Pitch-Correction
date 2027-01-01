#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""训练条件 latent diffusion: (z_hat, z_ot) -> z_ori。

数据三元组(均归一化到 [-1,1], 除以 fsq_scale):
  x0   = z_ori  = fsq_decode(ori codes)     [T,64] 目标(on-manifold + 音准对)
  z_hat        = transformer 输出            [T,64] 音准对但 off-manifold
  z_ot         = outtune VAE latent          [T,64] on-manifold 但跑调
  cond = concat([z_hat, z_ot], dim=1)        [T,128]

训练: epsilon-prediction DDPM。推理: DDIM(全生成) + SDEdit(从 z_hat 精修) 两种。
eval: 对 8 首测试曲 decode 出 baseline(z_hat)/GT(z_ori)/diff 三种 wav + 测 250Hz drone。
用法:
    python train_diffusion.py --gpu 0 --limit 100 --epochs 100
"""
import os
import sys

_THREADS = os.environ.get("ALIGN_NUM_THREADS", "4")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, _THREADS)

import argparse  # noqa: E402
import logging  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

sys.path.insert(0, str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/script/data_preprocess/audio_align")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from preprocess_align import load_id_list  # noqa: E402
from dataset import load_npz  # noqa: E402
from vae_fsq import SR, decode_chunked, fsq_decode, load_scale, load_vae  # noqa: E402
from diffusion import GaussianDiffusion, UNet1d  # noqa: E402

DEFAULT_ROOT = Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))
TEST_IDS = ["181950", "188067", "197644", "200070", "201297", "202501", "203030", "203150"]


def tone_db(wav, f0=250.0, half=2.0):
    x = np.asarray(wav.mean(axis=0), dtype=np.float64)
    X = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / SR)
    sel = (f >= f0 - half) & (f <= f0 + half)
    return 10 * np.log10(X[sel].sum() + 1e-12)


def snr_db(ref, est):
    n = min(ref.shape[-1], est.shape[-1])
    r = ref[:, :n].double()
    e = est[:, :n].double()
    return 10 * np.log10((r ** 2).sum() / ((e - r) ** 2).sum() + 1e-12)


class DiffusionDataset(Dataset):
    def __init__(self, ids, cache_dir, zhat_dir, ot_dir, scale, window_len=750):
        self.scale = scale.numpy().astype(np.float32)   # [64]
        self.window_len = window_len
        self.ids = []
        for sid in ids:
            zh = zhat_dir / f"{sid}.npy"
            ot = ot_dir / f"{sid}.npy"
            ori = cache_dir / "ori" / f"{sid}.npz"
            if not (zh.exists() and ot.exists() and ori.exists()):
                continue
            with np.load(ori, allow_pickle=False) as z:
                if "fsq_codes" not in z.files or len(z["fsq_codes"]) < window_len:
                    continue
            self.ids.append(sid)
        self.cache_dir = cache_dir
        self.zhat_dir = zhat_dir
        self.ot_dir = ot_dir

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        sid = self.ids[idx]
        W = self.window_len
        z_hat = np.load(self.zhat_dir / f"{sid}.npy")[:W].astype(np.float32)   # [W,64]
        z_ot = np.load(self.ot_dir / f"{sid}.npy")[:W].astype(np.float32)     # [W,64]
        with np.load(self.cache_dir / "ori" / f"{sid}.npz", allow_pickle=False) as z:
            codes = z["fsq_codes"][:W]
        z_ori = fsq_decode(torch.from_numpy(codes.astype(np.int64)),
                           torch.from_numpy(self.scale), 17).numpy().astype(np.float32)  # [W,64]

        x0 = (z_ori / self.scale).T                                    # [64,W] in [-1,1]
        cond = np.concatenate([z_hat / self.scale, z_ot / self.scale], axis=1).T  # [128,W]
        return torch.from_numpy(x0), torch.from_numpy(cond)


def load_pair(sid, cache_dir, zhat_dir, ot_dir, scale, window_len, device):
    """加载一首测试曲的 (z_hat, z_ot, z_ori) 归一化张量, 供 eval。"""
    W = window_len
    z_hat = torch.from_numpy(np.load(zhat_dir / f"{sid}.npy")[:W].astype(np.float32)).to(device)
    z_ot = torch.from_numpy(np.load(ot_dir / f"{sid}.npy")[:W].astype(np.float32)).to(device)
    with np.load(cache_dir / "ori" / f"{sid}.npz", allow_pickle=False) as z:
        codes = z["fsq_codes"][:W]
    z_ori = fsq_decode(torch.from_numpy(codes.astype(np.int64)), scale, 17).to(device)  # [W,64]
    scale_dev = scale.to(device)
    z_hat_n = z_hat / scale_dev
    z_ot_n = z_ot / scale_dev
    cond = torch.cat([z_hat_n, z_ot_n], dim=1).T.unsqueeze(0)   # [1,128,W]
    x0_n = (z_ori / scale_dev).T.unsqueeze(0)                  # [1,64,W]
    return cond, x0_n, z_hat, z_ot, z_ori


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=str(DEFAULT_ROOT))
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--zhat-dir", default=None, help="默认 <cache>/zhat")
    p.add_argument("--ot-dir", default=None, help="默认 <cache>/outtune_lat")
    p.add_argument("--id-list", default=None, help="默认 <cache>/ids_complete.txt")
    p.add_argument("--scale-path", default=None, help="默认 <model_dir>/fsq_scale.npy")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--limit", type=int, default=0, help="训练用前 N 首(0=全部有数据的)")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--window-len", type=int, default=750)
    p.add_argument("--base", type=int, default=128, help="UNet base 通道")
    p.add_argument("--n-timesteps", type=int, default=1000)
    p.add_argument("--ddim-steps", type=int, default=50)
    p.add_argument("--out", default=None, help="eval wav 输出目录, 默认 <root>/test_output/diffusion")
    p.add_argument("--save", default=None, help="模型保存路径")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    log = logging.getLogger("train_diffusion")
    torch.manual_seed(0)
    np.random.seed(0)

    root = Path(args.root)
    cache = Path(args.cache_dir) if args.cache_dir else root / "data" / "cache"
    zhat_dir = Path(args.zhat_dir) if args.zhat_dir else cache / "zhat"
    ot_dir = Path(args.ot_dir) if args.ot_dir else cache / "outtune_lat"
    scale_path = Path(args.scale_path) if args.scale_path else Path(__file__).resolve().parent / "fsq_scale.npy"
    id_list_path = Path(args.id_list) if args.id_list else cache / "ids_complete.txt"

    device = f"cuda:{args.gpu}"
    scale = load_scale(scale_path)
    ids = load_id_list(id_list_path)
    # 测试曲不放进训练集
    train_ids = [sid for sid in ids if sid not in TEST_IDS]
    if args.limit:
        train_ids = train_ids[:args.limit]

    ds = DiffusionDataset(train_ids, cache, zhat_dir, ot_dir, scale, args.window_len)
    log.info("训练集: %d/%d 首(有 zhat+outtune_lat+ori 且 >=%d 帧)",
             len(ds), len(train_ids), args.window_len)
    if len(ds) == 0:
        log.error("训练集为空, 先跑 encode_outtune_latent.py 和 gen_transformer_zhat.py")
        return
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=4,
                        pin_memory=True, drop_last=True)

    unet = UNet1d(in_ch=192, out_ch=64, base=args.base).to(device)
    diff = GaussianDiffusion(unet, n_timesteps=args.n_timesteps).to(device)
    n_params = sum(p.numel() for p in unet.parameters()) / 1e6
    log.info("UNet 参数量 %.1fM", n_params)
    opt = torch.optim.AdamW(unet.parameters(), lr=args.lr, weight_decay=0.0)

    t0 = time.time()
    global_step = 0
    for epoch in range(args.epochs):
        for x0, cond in loader:
            x0, cond = x0.to(device), cond.to(device)
            loss = diff.training_losses(x0, cond)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
            opt.step()
            global_step += 1
            if global_step % 20 == 0:
                el = time.time() - t0
                log.info("epoch %d step %d loss=%.5f %.1fs", epoch, global_step, loss.item(), el)

    if args.save:
        torch.save({"model": unet.state_dict(), "args": vars(args)}, args.save)
        log.info("已保存模型 %s", args.save)

    # ---- eval: 8 首测试曲 decode + 测 drone ----
    log.info("开始 eval...")
    vae = load_vae(device=device, dtype="float32")
    out_dir = Path(args.out) if args.out else root / "test_output" / "diffusion"
    out_dir.mkdir(parents=True, exist_ok=True)
    import soundfile as sf

    for sid in TEST_IDS:
        try:
            cond, x0_n, z_hat, z_ot, z_ori = load_pair(
                sid, cache, zhat_dir, ot_dir, scale, args.window_len, device)
            W = z_hat.shape[0]
            # 全生成 DDIM
            x_gen = diff.sample_ddim(cond, n_steps=args.ddim_steps)        # [1,64,W]
            z_gen = (x_gen[0].T * scale.to(device))                       # [W,64]
            # SDEdit 精修: 从 z_hat 起步
            x_edit = diff.sample_ddim(cond, n_steps=args.ddim_steps,
                                      x_start=(z_hat / scale.to(device)).T.unsqueeze(0), start_frac=0.5)
            z_edit = (x_edit[0].T * scale.to(device))                     # [W,64]

            wav_base = decode_chunked(z_hat, vae)
            wav_gt = decode_chunked(z_ori, vae)
            wav_gen = decode_chunked(z_gen, vae)
            wav_edit = decode_chunked(z_edit, vae)

            g = tone_db(wav_gt)
            b = tone_db(wav_base)
            gn = tone_db(wav_gen)
            ed = tone_db(wav_edit)
            log.info("[%s] drone GT=%+.1f baseline=%+.1f(+%.1f) diff_gen=%+.1f(+%.1f) diff_edit=%+.1f(+%.1f)",
                     sid, g, b, b - g, gn, gn - g, ed, ed - g)
            log.info("[%s] SNR vs GT: baseline=%.2f diff_gen=%.2f diff_edit=%.2f dB",
                     sid, snr_db(wav_gt, wav_base), snr_db(wav_gt, wav_gen), snr_db(wav_gt, wav_edit))

            sf.write(str(out_dir / f"{sid}_base.wav"), wav_base.T.numpy(), SR)
            sf.write(str(out_dir / f"{sid}_gt.wav"), wav_gt.T.numpy(), SR)
            sf.write(str(out_dir / f"{sid}_diff.wav"), wav_gen.T.numpy(), SR)
            sf.write(str(out_dir / f"{sid}_diff_edit.wav"), wav_edit.T.numpy(), SR)
        except Exception as e:  # noqa: BLE001
            log.warning("[%s] eval 失败: %s", sid, e)

    log.info("完成。")


if __name__ == "__main__":
    main()
