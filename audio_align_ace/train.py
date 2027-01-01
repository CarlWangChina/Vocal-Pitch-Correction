#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""audio_align_ace 训练入口: DDP 多卡, FSQ 码分类(CE)单目标, 无 f0 头。"""
from __future__ import annotations

import argparse
import logging
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from dataset import FsqAlignDataset, collate, load_ids, load_npz, build_feature
from model import FsqAlignConfig, FsqAlignModel, LatentDiscriminator

log = logging.getLogger("train_ace")


def setup_dist():
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    torch.cuda.set_device(local_rank)
    if world_size > 1:
        dist.init_process_group(backend="nccl")
    return rank, local_rank, world_size


def is_main(rank):
    return rank == 0


def code_loss(logits, targets, mask, dim_weights=None):
    """logits (B,T,D,L), targets (B,T,D), mask (B,T) True=pad -> 标量 CE。

    dim_weights (D,) 可选: 逐维权重(如 fsq_scale 归一化到均值 1), 按 latent 维重要性加权 CE。
    """
    B, T, D = targets.shape
    V = logits.shape[-1]
    tgt = targets.clone()
    tgt[mask] = -100
    ce = F.cross_entropy(logits.reshape(-1, V), tgt.reshape(-1).long(), reduction="none")
    ce = ce.reshape(B, T, D).masked_fill(mask.unsqueeze(-1), 0.0)
    denom = max(int((~mask).sum()), 1) * D
    if dim_weights is not None:
        ce = ce * dim_weights.to(ce.device).view(1, 1, D)
    return ce.sum() / denom


def code_acc(logits, targets, mask):
    pred = logits.argmax(dim=-1)                      # (B,T,D)
    ok = (pred == targets) & (~mask.unsqueeze(-1))
    return ok.sum().float() / ok.numel()


def f0_loss(logits, targets, mask):
    """logits (B,T,C), targets (B,T), mask (B,T) True=pad -> 标量帧级 CE。"""
    C = logits.shape[-1]
    tgt = targets.clone()
    tgt[mask] = -100
    ce = F.cross_entropy(logits.reshape(-1, C), tgt.reshape(-1).long(), reduction="none")
    denom = max(int((~mask).sum()), 1)
    return ce.sum() / denom


def f0_acc(logits, targets, mask):
    pred = logits.argmax(dim=-1)                      # (B,T)
    ok = (pred == targets) & (~mask)
    return ok.sum().float() / max(int((~mask).sum()), 1)


def lsgan_d_loss(real_out, fake_out):
    """LSGAN 判别器 loss: D(real)->1, D(fake)->0。"""
    return ((real_out - 1.0) ** 2).mean() + (fake_out ** 2).mean()


def lsgan_g_loss(fake_out):
    """LSGAN 生成器(对抗) loss: D(fake)->1。"""
    return ((fake_out - 1.0) ** 2).mean()


def feature_matching_loss(real_feats, fake_feats):
    """feature matching: 逼 fake 的判别器中间特征贴近 real(稳定训练)。"""
    loss = 0.0
    for rf, ff in zip(real_feats, fake_feats):
        loss = loss + F.l1_loss(ff, rf.detach())
    return loss


TEST_IDS = ["181950", "188067", "197644", "200070", "201297", "202501", "203030", "203150"]


def infer_test_samples(model, cache_dir, out_dir, device, max_frames=750):
    """对测试 id 跑一次自回归推理, 保存 FSQ 码 + 反量化 latent(波形待 VAE 解码)。"""
    m = model.module if hasattr(model, "module") else model   # DDP 解包
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ok = 0
    for sid in TEST_IDS:
        try:
            ts = load_npz(cache_dir, "timeshift", sid)
            ot = load_npz(cache_dir, "outtune", sid)
            ori = load_npz(cache_dir, "ori", sid)
            if "fsq_codes" not in ori:
                log.warning("测试样本 %s 缺 fsq_codes, 跳过", sid)
                continue
            T = min(len(ts["ppg"]) // 2, len(ot["ppg"]) // 2, len(ori["fsq_codes"]), max_frames)
            feat_ts = torch.from_numpy(build_feature(ts, T)).float().unsqueeze(0).to(device)
            feat_ot = torch.from_numpy(build_feature(ot, T)).float().unsqueeze(0).to(device)
            codes, f0_bins, latent = m.generate(feat_ts, feat_ot)
            np.save(out_dir / f"{sid}_codes.npy", codes[0].cpu().numpy().astype(np.uint8))
            np.save(out_dir / f"{sid}_f0_bins.npy", f0_bins[0].cpu().numpy().astype(np.int64))
            np.save(out_dir / f"{sid}_lat.npy", latent[0].cpu().numpy().astype(np.float32))
            ok += 1
        except Exception as e:  # noqa: BLE001
            log.warning("测试样本 %s 推理失败: %s", sid, e)
    log.info("已保存 %d/%d 个测试样本 codes+latent 到 %s", ok, len(TEST_IDS), out_dir)


def save_ckpt(model, opt, sched, step, epoch, cfg, path, rank, disc=None, opt_d=None):
    if rank != 0:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    state = {
        "model": model.module.state_dict(),
        "optimizer": opt.state_dict(),
        "scheduler": sched.state_dict() if sched else None,
        "step": step,
        "epoch": epoch,
        "config": cfg,
    }
    if disc is not None:
        d = disc.module if hasattr(disc, "module") else disc
        state["disc"] = d.state_dict()
        if opt_d is not None:
            state["opt_d"] = opt_d.state_dict()
    torch.save(state, tmp)
    os.replace(tmp, path)
    log.info("已保存 checkpoint: %s (step %d)", path, step)


def load_ckpt(path, model, opt, sched, warm=False, disc=None, opt_d=None):
    path = Path(path)
    if not path.is_file():
        return 0, 0
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = model.module if hasattr(model, "module") else model
    if warm:
        model_sd = m.state_dict()
        ck_sd = ck["model"]
        load_sd = {}
        for k, v in ck_sd.items():
            if k not in model_sd:
                continue
            mv = model_sd[k]
            if mv.shape == v.shape:
                load_sd[k] = v
            elif (mv.ndim >= 2 and v.ndim == mv.ndim and mv.shape[0] == v.shape[0]
                  and mv.shape[1] > v.shape[1]):
                # 输入维变大(如 feat_proj 加了 mel 通道): 前缀列拷贝, 新增列随机初始化
                v2 = mv.detach().clone()
                v2[:, : v.shape[1]] = v
                load_sd[k] = v2
                log.info("热启动: %s 输入维 %d->%d, 前缀列已拷贝", k, v.shape[1], mv.shape[1])
        missing = [k for k in model_sd if k not in load_sd]
        unexpected = [k for k in ck_sd if k not in model_sd]
        m.load_state_dict(load_sd, strict=False)
        if missing:
            log.info("热启动: %d 个参数保持随机初始化: %s", len(missing), missing)
        if unexpected:
            log.warning("热启动: %d 个 ckpt 参数在模型里不存在, 已忽略: %s", len(unexpected), unexpected)
        return 0, 0
    m.load_state_dict(ck["model"])
    if opt is not None and "optimizer" in ck:
        opt.load_state_dict(ck["optimizer"])
    if sched is not None and ck.get("scheduler"):
        sched.load_state_dict(ck["scheduler"])
    if disc is not None and "disc" in ck:
        d = disc.module if hasattr(disc, "module") else disc
        d.load_state_dict(ck["disc"])
        if opt_d is not None and "opt_d" in ck:
            opt_d.load_state_dict(ck["opt_d"])
    return ck.get("step", 0), ck.get("epoch", 0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default="config.yaml")
    p.add_argument("--ckpt", type=str, default=None)
    p.add_argument("--warm-start", action="store_true",
                   help="热启动: 只加载模型权重(strict=False), 优化器/调度器从零")
    args = p.parse_args()

    rank, local_rank, world_size = setup_dist()
    logging.basicConfig(
        level=logging.INFO if rank == 0 else logging.WARNING,
        format=f"[rank{rank}] %(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    torch.manual_seed(cfg["train"]["seed"])
    np.random.seed(cfg["train"]["seed"])

    root = Path(cfg["root"])
    cache_dir = Path(cfg["cache_dir"])
    ckpt_dir = Path(cfg["ckpt_dir"])

    mc = cfg["model"]
    model_cfg = FsqAlignConfig(
        d_model=mc["d_model"], n_head=mc["n_head"],
        n_enc_layers=mc["n_enc_layers"], n_dec_layers=mc["n_dec_layers"],
        d_ff=mc["d_ff"], dropout=mc["dropout"],
        ppg_dim=mc["ppg_dim"], vec_dim=mc["vec_dim"],
        mel_dim=mc["mel_dim"],
        latent_dim=mc["latent_dim"], fsq_levels=mc["fsq_levels"],
        f0_bins=mc["f0_bins"],
        rope_base=mc["rope_base"], max_seq_len=mc["max_seq_len"],
        fsq_scale_path=mc["fsq_scale_path"],
    )

    dc = cfg["data"]
    chunk_frames = int(round(dc["chunk_s"] * dc["model_rate"]))   # 30 * 25 = 750

    train_ids, val_ids = load_ids(cfg["id_list"], dc["val_fraction"], cfg["train"]["seed"])
    train_ds = FsqAlignDataset(train_ids, cache_dir, chunk_frames, is_train=True, seed=cfg["train"]["seed"])
    val_ds = FsqAlignDataset(val_ids, cache_dir, chunk_frames, is_train=False, seed=cfg["train"]["seed"])
    log.info("train %d, val %d, chunk_frames=%d", len(train_ds), len(val_ds), chunk_frames)

    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank,
                                       shuffle=True, seed=cfg["train"]["seed"])
    train_loader = DataLoader(train_ds, batch_size=cfg["train"]["batch_size"],
                              sampler=train_sampler, num_workers=dc["num_workers"],
                              collate_fn=collate, pin_memory=dc["pin_memory"],
                              drop_last=True, persistent_workers=dc["num_workers"] > 0)
    val_loader = DataLoader(val_ds, batch_size=cfg["train"]["batch_size"], shuffle=False,
                            num_workers=dc["num_workers"], collate_fn=collate,
                            pin_memory=dc["pin_memory"])

    model = FsqAlignModel(model_cfg).cuda(local_rank)
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)
    # DDP 包装器不转发自定义方法(dequantize/soft_dequantize 等), 需解包调用
    model_ref = model.module if hasattr(model, "module") else model
    log.info("模型参数量 %.1fM", sum(p.numel() for p in model.parameters()) / 1e6)

    tr = cfg["train"]
    dim_weights = None
    if tr.get("code_dim_weight", "none") == "scale":
        scale = np.load(mc["fsq_scale_path"]).astype(np.float32)
        dim_weights = torch.from_numpy(scale / scale.mean())
        log.info("code_loss 逐维加权 scale: 权重 min %.2f max %.2f",
                 dim_weights.min().item(), dim_weights.max().item())
    opt = torch.optim.AdamW(model.parameters(), lr=tr["lr"],
                            weight_decay=tr["weight_decay"], betas=(0.9, 0.95))
    total_steps = len(train_loader) * tr["epochs"]

    def lr_lambda(step):
        if step < tr["warmup_steps"]:
            return step / max(1, tr["warmup_steps"])
        progress = (step - tr["warmup_steps"]) / max(1, total_steps - tr["warmup_steps"])
        progress = min(1.0, progress)
        ratio = tr["min_lr"] / tr["lr"]
        return ratio + (1 - ratio) * 0.5 * (1 + np.cos(np.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    # ---- latent 判别器(打 250Hz drone: 逼预测 latent 落回流形) ----
    gan_cfg = tr.get("gan") or {}
    gan_enable = bool(gan_cfg.get("enable", False))
    disc = opt_d = None
    if gan_enable:
        feat_dim = model_cfg.feat_dim                         # 1638(含 mel)
        disc = LatentDiscriminator(latent_dim=mc["latent_dim"], cond_dim=feat_dim).cuda(local_rank)
        if world_size > 1:
            disc = DDP(disc, device_ids=[local_rank], find_unused_parameters=False)
        opt_d = torch.optim.AdamW(disc.parameters(), lr=gan_cfg.get("lr", tr["lr"]),
                                  weight_decay=0.0, betas=(0.5, 0.9))
        log.info("启用 latent 判别器: lr=%.2e adv_w=%.2f fm_w=%.2f start_step=%d",
                 gan_cfg.get("lr", tr["lr"]), gan_cfg.get("adv_weight", 1.0),
                 gan_cfg.get("fm_weight", 2.0), gan_cfg.get("start_step", 0))

    start_step, start_epoch = 0, 0
    ckpt_path = args.ckpt or str(ckpt_dir / "latest.pt")
    if Path(ckpt_path).is_file():
        start_step, start_epoch = load_ckpt(ckpt_path, model, opt, sched,
                                            warm=args.warm_start, disc=disc, opt_d=opt_d)
        if args.warm_start:
            log.info("热启动自 %s (仅模型权重)", ckpt_path)
        else:
            log.info("续训自 %s (step %d, epoch %d)", ckpt_path, start_step, start_epoch)

    model.train()
    global_step = start_step
    t0 = time.time()

    for epoch in range(start_epoch, tr["epochs"]):
        train_sampler.set_epoch(epoch)
        for batch in train_loader:
            global_step += 1
            feat_ts = batch["feat_ts"].cuda(local_rank, non_blocking=True)
            feat_ot = batch["feat_ot"].cuda(local_rank, non_blocking=True)
            fsq_codes_ori = batch["fsq_codes_ori"].cuda(local_rank, non_blocking=True)
            f0_bins_ori = batch["f0_bins_ori"].cuda(local_rank, non_blocking=True)
            mask = batch["mask"].cuda(local_rank, non_blocking=True)

            fsq_logits, f0_logits = model(feat_ts, feat_ot, fsq_codes_ori, f0_bins_ori,
                                          enc_padding_mask=mask, dec_padding_mask=mask)
            ce = code_loss(fsq_logits, fsq_codes_ori, mask, dim_weights=dim_weights)
            ce_f0 = f0_loss(f0_logits, f0_bins_ori, mask)
            base_loss = ce + tr.get("f0_loss_weight", 1.0) * ce_f0

            use_gan = gan_enable and global_step >= gan_cfg.get("start_step", 0)
            d_loss = adv = fm = None
            if use_gan:
                real = model_ref.dequantize(fsq_codes_ori)          # (B,T,64) on-manifold
                fake = model_ref.dequantize_ste(fsq_logits)         # (B,T,64) 硬量化+STE
                pad = mask.unsqueeze(-1)                            # (B,T,1)
                fake = torch.where(pad, real, fake)                 # 填充区 fake=real, 判别梯度=0
                real_in = real.permute(0, 2, 1)                     # (B,64,T)
                fake_in = fake.permute(0, 2, 1)
                cond = feat_ts                                      # (B,T,feat_dim) 音高上下文

                # D step: 训判别器区分 real/fake(fake 截断梯度, 不回流模型)
                real_out, real_feats = disc(real_in, cond)
                fake_out_d, _ = disc(fake_in.detach(), cond)
                d_loss = lsgan_d_loss(real_out, fake_out_d)
                opt_d.zero_grad(set_to_none=True)
                d_loss.backward()
                torch.nn.utils.clip_grad_norm_(disc.parameters(), tr["grad_clip"])
                opt_d.step()

                # G step: 对抗 + feature matching(fake 梯度流回模型)
                fake_out, fake_feats = disc(fake_in, cond)
                adv = lsgan_g_loss(fake_out)
                fm = feature_matching_loss(real_feats, fake_feats)
                loss = base_loss + gan_cfg.get("adv_weight", 1.0) * adv + gan_cfg.get("fm_weight", 2.0) * fm
            else:
                loss = base_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tr["grad_clip"])
            opt.step()
            sched.step()

            if global_step % tr["log_every"] == 0 and is_main(rank):
                lr = opt.param_groups[0]["lr"]
                el = time.time() - t0
                acc = code_acc(fsq_logits, fsq_codes_ori, mask)
                acc_f0 = f0_acc(f0_logits, f0_bins_ori, mask)
                msg = ("step %d epoch %d/%d loss=%.4f acc=%.4f f0_acc=%.4f lr=%.2e %.1fs"
                       % (global_step, epoch + 1, tr["epochs"], loss.item(), acc.item(),
                          acc_f0.item(), lr, el))
                if d_loss is not None:
                    msg += " d_loss=%.4f adv=%.4f fm=%.4f" % (d_loss.item(), adv.item(), fm.item())
                log.info(msg)

            if global_step % tr["save_every"] == 0:
                save_ckpt(model, opt, sched, global_step, epoch, cfg,
                          ckpt_dir / f"step{global_step}.pt", rank, disc=disc, opt_d=opt_d)
                save_ckpt(model, opt, sched, global_step, epoch, cfg,
                          ckpt_dir / "latest.pt", rank, disc=disc, opt_d=opt_d)

            if global_step % tr["eval_every"] == 0 and is_main(rank):
                model.eval()
                with torch.no_grad():
                    tot, tot_f0, n = 0.0, 0.0, 0
                    for vb in val_loader:
                        fsq_codes_v = vb["fsq_codes_ori"].cuda(local_rank)
                        f0_bins_v = vb["f0_bins_ori"].cuda(local_rank)
                        ml, ml_f0 = model(vb["feat_ts"].cuda(local_rank),
                                          vb["feat_ot"].cuda(local_rank),
                                          fsq_codes_v, f0_bins_v)
                        m = vb["mask"].cuda(local_rank)
                        tot += code_loss(ml, fsq_codes_v, m, dim_weights=dim_weights).item() * m.shape[0]
                        tot_f0 += f0_loss(ml_f0, f0_bins_v, m).item() * m.shape[0]
                        n += m.shape[0]
                log.info("eval code loss=%.4f f0 loss=%.4f", tot / max(1, n), tot_f0 / max(1, n))
                infer_test_samples(model, cache_dir,
                                   Path(cfg["root"]) / "test_output" / "audio_align_ace" / str(global_step),
                                   f"cuda:{local_rank}")
                model.train()

    save_ckpt(model, opt, sched, global_step, start_epoch + tr["epochs"], cfg,
              ckpt_dir / "latest.pt", rank, disc=disc, opt_d=opt_d)
    log.info("训练结束")
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
