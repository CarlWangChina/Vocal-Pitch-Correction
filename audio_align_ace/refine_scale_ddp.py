#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""大规模精修训练 (7卡 DDP 版): 确定性残差 + 冻结 decoder 的 STFT 幅度损失。

用 torchrun 启动:
    torchrun --nproc_per_node=7 --master_port=29501 refine_scale_ddp.py \
        --id-list <ids> --epochs 15 --out-tag refine_2k

每个 rank 一块卡, DistributedSampler 分数据, 梯度 DDP 自动 all-reduce。
eval + checkpoint 只在 rank 0。
"""
import argparse
import os
import random
import sys
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from pathlib import Path
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

sys.path.insert(0, str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/audio_align_ace")
sys.path.insert(0, str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/script/data_preprocess/audio_align")

import soundfile as sf
from diffusion import UNet1d
from train_diffusion import DiffusionDataset, load_pair, snr_db, tone_db
from vae_fsq import decode_chunked, load_scale, load_vae

TEST = ["181950", "188067", "197644", "200070", "201297", "202501", "203030", "203150"]


def stft_logmag(x, n_fft=2048, hop=512):
    B, C, S = x.shape
    win = torch.hann_window(n_fft, device=x.device)
    s = torch.stft(x.reshape(B * C, S), n_fft=n_fft, hop_length=hop,
                   win_length=n_fft, window=win, return_complex=True)
    return torch.log(s.abs() + 1e-4)


def refine_chunked(net, cond_full, device, chunk=100, halo=20):
    T = cond_full.shape[-1]
    delta = torch.zeros(1, 64, T, device=device)
    start = 0
    while start < T:
        lo = max(0, start - halo)
        hi = min(T, start + chunk + halo)
        dc = net(cond_full[:, :, lo:hi], torch.zeros(1, device=device, dtype=torch.long))
        d_lo = start - lo
        seg = min(chunk, T - start)
        delta[:, :, start:start + seg] = dc[:, :, d_lo:d_lo + seg]
        start += chunk
    return cond_full[:, :64] + delta


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--id-list", default=str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/data/cache/ids_refine_2k.txt")
    p.add_argument("--limit", type=int, default=0, help="训练用前 N 首(0=全部)")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--w-audio", type=int, default=100, help="短窗帧数(100=4s)")
    p.add_argument("--batch-size", type=int, default=2, help="每卡 batch size")
    p.add_argument("--acc", type=int, default=2, help="梯度累积步数")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--base", type=int, default=128, help="UNet base 通道")
    p.add_argument("--latent-weight", type=float, default=1.0, help="latent 损失权重(主导)")
    p.add_argument("--spec-weight", type=float, default=0.1, help="STFT 幅度损失权重(辅助)")
    p.add_argument("--save-every", type=int, default=5, help="每 N epoch 存 checkpoint")
    p.add_argument("--ckpt", default=None, help="从 checkpoint 续训(state_dict)")
    p.add_argument("--out-tag", default="refine_2k")
    args = p.parse_args()

    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = f"cuda:{local_rank}"
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    root = Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))
    cache = root / "data" / "cache"
    scale = load_scale(root / "audio_align_ace" / "fsq_scale.npy")
    vae = load_vae(device=device, dtype="float32")
    vae.requires_grad_(False)

    ids = [ln.strip() for ln in open(args.id_list) if ln.strip()]
    train = [s for s in ids if s not in TEST]
    if args.limit:
        train = train[:args.limit]
    ds = DiffusionDataset(train, cache, cache / "zhat", cache / "outtune_lat", scale, 750)
    if rank == 0:
        print(f"[rank0] train set: {len(ds)} songs (of {len(train)} ids)", flush=True)
    if len(ds) == 0:
        if rank == 0:
            print("ERROR: 训练集为空, 先跑 gen_transformer_zhat.py + encode_outtune_latent.py", flush=True)
        dist.destroy_process_group()
        return
    sampler = DistributedSampler(ds, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True)
    loader = DataLoader(ds, batch_size=args.batch_size, sampler=sampler, num_workers=2, pin_memory=True)

    net = UNet1d(in_ch=128, out_ch=64, base=args.base).to(device)
    if args.ckpt and os.path.exists(args.ckpt):
        net.load_state_dict(torch.load(args.ckpt, map_location=device))
        if rank == 0:
            print("resumed from", args.ckpt, flush=True)
    net = DDP(net, device_ids=[local_rank])
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr)
    scale_dev = scale.to(device)
    save_dir = root / "models" / "diffusion"
    save_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = save_dir / f"{args.out_tag}.pt"

    W = args.w_audio
    rng = random.Random(1234 + rank)
    t0 = time.time()
    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        net.train()
        opt.zero_grad()
        spec_avg = latent_avg = 0.0
        for bi, (x0, cond) in enumerate(loader):
            x0, cond = x0.to(device), cond.to(device)
            B = x0.shape[0]
            T = x0.shape[-1]
            off = rng.randint(0, T - W)
            z_hat_n = cond[:, :64, off:off + W]
            delta = net(cond[:, :128, off:off + W], torch.zeros(B, device=device, dtype=torch.long))
            z_ref_n = z_hat_n + delta
            z_ref = z_ref_n * scale_dev[None, :, None]
            z_ori_n = x0[:, :64, off:off + W]
            z_ori = z_ori_n * scale_dev[None, :, None]
            audio_ref = vae.decode(z_ref.float()).sample
            with torch.no_grad():
                audio_tgt = vae.decode(z_ori.float()).sample
            spec_loss = F.mse_loss(stft_logmag(audio_ref), stft_logmag(audio_tgt))
            latent_loss = F.mse_loss(z_ref_n, z_ori_n)
            loss = args.latent_weight * latent_loss + args.spec_weight * spec_loss
            (loss / args.acc).backward()
            if (bi + 1) % args.acc == 0:
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
            spec_avg += float(spec_loss.detach())
            latent_avg += float(latent_loss.detach())
        if rank == 0:
            spec_avg /= max(1, len(loader))
            latent_avg /= max(1, len(loader))
            el = time.time() - t0
            print(f"epoch {epoch} spec={spec_avg:.4f} latent={latent_avg:.4f} | {el / 60:.1f}min", flush=True)
            if (epoch + 1) % args.save_every == 0:
                torch.save(net.module.state_dict(), ckpt_path)
                print("saved", ckpt_path, flush=True)

    dist.barrier()

    if rank == 0:
        torch.save(net.module.state_dict(), ckpt_path)
        print("final saved", ckpt_path, flush=True)

        net.eval()
        out_dir = root / "test_output" / "diffusion" / args.out_tag
        out_dir.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            for sid in TEST:
                cond, x0_n, z_hat, z_ot, z_ori = load_pair(
                    sid, cache, cache / "zhat", cache / "outtune_lat", scale, 750, device)
                z_out = refine_chunked(net, cond, device)[0].T * scale_dev
                wav_gt = decode_chunked(z_ori, vae)
                wav_base = decode_chunked(z_hat, vae)
                wav_ref = decode_chunked(z_out, vae)
                rb = float(np.sqrt((wav_base.numpy() ** 2).mean()))
                rr = float(np.sqrt((wav_ref.numpy() ** 2).mean()))
                rg = float(np.sqrt((wav_gt.numpy() ** 2).mean()))
                g, b, r = tone_db(wav_gt), tone_db(wav_base), tone_db(wav_ref)
                print(f"[{sid}] drone GT={g:+.1f} base={b:+.1f}(+{b - g:.1f}) refine={r:+.1f}(+{r - g:.1f}) | "
                      f"rms base={rb:.4f} refine={rr:.4f}({rr / rb:.2f}x) gt={rg:.4f} | SNR={snr_db(wav_gt, wav_ref):.2f}",
                      flush=True)
                sf.write(str(out_dir / f"{sid}_refine.wav"), wav_ref.T.numpy(), 48000)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
