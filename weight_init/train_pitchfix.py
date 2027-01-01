#!/usr/bin/env python3
"""Six-GPU DDP training: outtune + aligned timeshift -> original RVQ/F0."""
from __future__ import annotations

import argparse
import csv
import logging
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from model import RvqAlignConfig, RvqAlignModel
from pitchfix_dataset import PitchFixDataset, collate, load_ids
from train_cur import f0_acc, f0_loss, load_ckpt, rvq_heads_loss

log = logging.getLogger("train_pitchfix")


def setup_dist():
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    torch.cuda.set_device(local_rank)
    if world_size > 1:
        dist.init_process_group(backend="nccl")
    return rank, local_rank, world_size


def model_config(mc):
    return RvqAlignConfig(
        d_model=mc["d_model"], n_head=mc["n_head"],
        n_enc_layers=mc["n_enc_layers"], n_dec_layers=mc["n_dec_layers"],
        d_ff=mc["d_ff"], dropout=mc["dropout"],
        ppg_dim=mc["ppg_dim"], vec_dim=mc["vec_dim"], mel_dim=mc["mel_dim"],
        latent_dim=mc["latent_dim"], num_quantizers=mc["num_quantizers"],
        codebook_size=mc["codebook_size"], f0_bins=mc["f0_bins"],
        rope_base=mc["rope_base"], max_seq_len=mc["max_seq_len"],
        rvq_codebook_path=mc["rvq_codebook_path"])


def layer_weights(tr, q):
    raw = tr.get("rvq_head_weights")
    if raw is None:
        return None
    if len(raw) != q or any(float(x) < 0 for x in raw) or sum(raw) <= 0:
        raise ValueError("rvq_head_weights must be nonnegative, nonzero, and length Q")
    return [float(x) * q / sum(raw) for x in raw]


def save_checkpoint(model, opt, sched, step, epoch, cfg, path, rank,
                    alignment_payload):
    if rank != 0:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = model.module if hasattr(model, "module") else model
    state = {
        "model": raw.state_dict(),
        "optimizer": opt.state_dict(),
        "scheduler": sched.state_dict(),
        "step": int(step),
        "epoch": int(epoch),
        "config": cfg,
        "alignment_model": alignment_payload["model_state_dict"],
        "alignment_config": alignment_payload["config"],
        "alignment_usage": {
            "method": "keypoint global shift + hard DTW on cached 25 Hz Whisper features",
            "differentiable_end_to_end": False,
            "map_directory": cfg["data"]["alignment_dir"],
        },
    }
    tmp = path.with_suffix(".pt.tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)
    log.info("saved %s at step %d", path, step)


def append_csv(path, row, header):
    path = Path(path)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(header)
        writer.writerow(row)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--warm-start", action="store_true")
    p.add_argument("--ckpt-dir", default=None)
    p.add_argument("--max-steps", type=int, default=None,
                   help="number of additional optimizer updates for this launch")
    args = p.parse_args()
    if args.max_steps is not None and not args.ckpt_dir:
        p.error("--max-steps requires an isolated --ckpt-dir")

    rank, local_rank, world_size = setup_dist()
    logging.basicConfig(level=logging.INFO if rank == 0 else logging.WARNING,
                        format=f"[rank{rank}] %(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    tr, dc = cfg["train"], cfg["data"]
    torch.manual_seed(int(tr["seed"]))
    np.random.seed(int(tr["seed"]))

    ckpt_dir = Path(args.ckpt_dir or cfg["ckpt_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    alignment_payload = torch.load(dc["alignment_checkpoint"], map_location="cpu",
                                   weights_only=True)
    if rank == 0:
        log.info("alignment weights: %s; tensors=%d", dc["alignment_checkpoint"],
                 len(alignment_payload["model_state_dict"]))

    train_ids, val_ids = load_ids(dc["id_list"], dc["val_fraction"], tr["seed"])
    C = int(round(dc["chunk_s"] * dc["model_rate"]))
    train_ds = PitchFixDataset(train_ids, dc["cache_dir"], dc["alignment_dir"], C,
                               is_train=True, seed=tr["seed"])
    val_ds = PitchFixDataset(val_ids, dc["cache_dir"], dc["alignment_dir"], C,
                             is_train=False, seed=tr["seed"])
    sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank,
                                 shuffle=True, seed=tr["seed"])
    train_loader = DataLoader(
        train_ds, batch_size=tr["batch_size"], sampler=sampler,
        num_workers=dc["num_workers"], collate_fn=collate,
        pin_memory=dc["pin_memory"], drop_last=True,
        persistent_workers=dc["num_workers"] > 0,
        prefetch_factor=dc.get("prefetch_factor", 2))
    val_loader = DataLoader(
        val_ds, batch_size=tr["batch_size"], shuffle=False,
        num_workers=min(2, dc["num_workers"]), collate_fn=collate,
        pin_memory=dc["pin_memory"],
        persistent_workers=dc["num_workers"] > 0,
        prefetch_factor=dc.get("prefetch_factor", 2))
    if rank == 0:
        log.info("train=%d val=%d chunk=%d frames (%.1fs), routes=outtune+timeshift->ori",
                 len(train_ds), len(val_ds), C, dc["chunk_s"])

    model = RvqAlignModel(model_config(cfg["model"]))
    # shift_head is diagnostic-only and absent from this loss; freeze it before
    # DDP so no unused-parameter error or meaningless optimizer state is created.
    model.shift_head.requires_grad_(False)
    model = model.cuda(local_rank)
    raw = model
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)
        raw = model.module
    if rank == 0:
        log.info("model parameters=%.1fM, world_size=%d, visible=%s",
                 sum(p.numel() for p in model.parameters()) / 1e6,
                 world_size, os.environ.get("CUDA_VISIBLE_DEVICES", "unset"))

    lw = layer_weights(tr, raw.cfg.num_quantizers)
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                            lr=tr["lr"], weight_decay=tr["weight_decay"],
                            betas=(0.9, 0.95))
    total_steps = max(1, len(train_loader) * tr["epochs"])

    def lr_lambda(step):
        if step < tr["warmup_steps"]:
            return step / max(1, tr["warmup_steps"])
        progress = min(1.0, (step - tr["warmup_steps"]) /
                       max(1, total_steps - tr["warmup_steps"]))
        ratio = tr["min_lr"] / tr["lr"]
        return ratio + (1 - ratio) * 0.5 * (1 + np.cos(np.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    start_step = start_epoch = 0
    ckpt = args.ckpt or (tr.get("warm_start_ckpt") if args.warm_start else None) \
        or str(ckpt_dir / "latest.pt")
    if Path(ckpt).is_file():
        start_step, start_epoch = load_ckpt(ckpt, model, opt, sched,
                                            warm=args.warm_start)
        if rank == 0:
            log.info("%s %s (step=%d epoch=%d)",
                     "warm-start" if args.warm_start else "resume", ckpt,
                     start_step, start_epoch)
    elif args.ckpt or args.warm_start:
        raise FileNotFoundError(ckpt)

    csv_path = ckpt_dir / "loss_curve.csv"
    csv_header = ["step", "epoch", "kind", "loss", "code_loss", "f0_loss",
                  "l2_loss", "lr", "code_acc", "f0_acc"]
    model.train()
    global_step = start_step
    stop = False
    t0 = time.time()
    for epoch in range(start_epoch, tr["epochs"]):
        sampler.set_epoch(epoch)
        for batch in train_loader:
            if args.max_steps is not None and global_step >= start_step + args.max_steps:
                stop = True
                break
            feat_ts = batch["feat_ts"].cuda(local_rank, non_blocking=True)
            feat_ot = batch["feat_ot"].cuda(local_rank, non_blocking=True)
            codes_ts = batch["codes_ts"].cuda(local_rank, non_blocking=True)
            codes_ot = batch["codes_ot"].cuda(local_rank, non_blocking=True)
            codes_ori = batch["codes_ori"].cuda(local_rank, non_blocking=True)
            f0_ori = batch["f0_bins_ori"].cuda(local_rank, non_blocking=True)
            mask = batch["mask"].cuda(local_rank, non_blocking=True)

            h = raw._hidden(feat_ts, feat_ot, codes_ts, codes_ot, codes_ori, f0_ori,
                            enc_padding_mask=mask, dec_padding_mask=mask)
            ce, acc, accs, l2 = rvq_heads_loss(
                raw, h, codes_ori, mask, lw, l2_w=tr["rvq_soft_l2_weight"],
                codebook=raw.codebook)
            f0_logits = raw.f0_head(h)
            ce_f0 = f0_loss(f0_logits, f0_ori, mask)
            acc_f0 = f0_acc(f0_logits, f0_ori, mask)
            loss = ce + tr["f0_loss_weight"] * ce_f0 + tr["rvq_soft_l2_weight"] * l2
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {global_step + 1}")

            # LambdaLR starts at lr=0 during warmup, so the first optimizer step
            # is intentionally unchanged. Check a real nonzero-LR second step.
            probe = raw.ts_feat_proj.weight.detach().clone() \
                if global_step < start_step + 2 else None
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), tr["grad_clip"])
            if not torch.isfinite(grad_norm):
                raise FloatingPointError(f"non-finite gradient at step {global_step + 1}")
            opt.step()
            sched.step()
            global_step += 1
            if probe is not None and rank == 0:
                delta = (raw.ts_feat_proj.weight.detach() - probe).norm().item()
                log.info("UPDATE_CHECK step=%d ts_feat_proj_delta_l2=%.8f grad_norm=%.4f lr=%.3e",
                         global_step, delta, float(grad_norm), opt.param_groups[0]["lr"])
                if global_step == start_step + 2 and delta <= 0:
                    raise RuntimeError("optimizer did not update ts_feat_proj at nonzero lr")

            if global_step % tr["log_every"] == 0 and rank == 0:
                lr = opt.param_groups[0]["lr"]
                mem = torch.cuda.max_memory_allocated(local_rank) / 1e9
                log.info("step=%d epoch=%d loss=%.4f code=%.4f f0=%.4f l2=%.4f "
                         "acc=%.4f f0_acc=%.4f lr=%.2e mem=%.1fG elapsed=%.1fs",
                         global_step, epoch + 1, float(loss), float(ce), float(ce_f0),
                         float(l2), acc, float(acc_f0), lr, mem, time.time() - t0)
                append_csv(csv_path, [global_step, epoch + 1, "train", float(loss),
                                      float(ce), float(ce_f0), float(l2), lr, acc,
                                      float(acc_f0)], csv_header)
            if global_step % tr["save_every"] == 0:
                save_checkpoint(model, opt, sched, global_step, epoch, cfg,
                                ckpt_dir / "latest.pt", rank, alignment_payload)

            if global_step % tr["eval_every"] == 0 and rank == 0:
                model.eval()
                totals = np.zeros(6, dtype=np.float64)
                with torch.no_grad():
                    for bi, vb in enumerate(val_loader):
                        if bi >= tr.get("max_val_batches", 8):
                            break
                        m = vb["mask"].cuda(local_rank)
                        co = vb["codes_ori"].cuda(local_rank)
                        fo = vb["f0_bins_ori"].cuda(local_rank)
                        hv = raw._hidden(
                            vb["feat_ts"].cuda(local_rank), vb["feat_ot"].cuda(local_rank),
                            vb["codes_ts"].cuda(local_rank), vb["codes_ot"].cuda(local_rank),
                            co, fo, enc_padding_mask=m, dec_padding_mask=m)
                        cv, av, _, lv = rvq_heads_loss(
                            raw, hv, co, m, lw, l2_w=tr["rvq_soft_l2_weight"],
                            codebook=raw.codebook)
                        fl = raw.f0_head(hv)
                        fv = f0_loss(fl, fo, m)
                        fa = f0_acc(fl, fo, m)
                        n = m.shape[0]
                        totals += np.array([float(cv), float(fv), float(lv), av,
                                            float(fa), n]) * np.array(
                                                [n, n, n, n, n, 1])
                denom = max(1.0, totals[5])
                vcode, vf0, vl2, vacc, vfacc = totals[:5] / denom
                vloss = vcode + tr["f0_loss_weight"] * vf0 + tr["rvq_soft_l2_weight"] * vl2
                log.info("eval step=%d loss=%.4f code=%.4f f0=%.4f l2=%.4f "
                         "acc=%.4f f0_acc=%.4f batches=%d", global_step, vloss,
                         vcode, vf0, vl2, vacc, vfacc,
                         min(len(val_loader), tr.get("max_val_batches", 8)))
                append_csv(csv_path, [global_step, epoch + 1, "eval", vloss, vcode,
                                      vf0, vl2, "", vacc, vfacc], csv_header)
                model.train()
        if stop:
            break

    save_checkpoint(model, opt, sched, global_step, epoch, cfg,
                    ckpt_dir / "latest.pt", rank, alignment_payload)
    if rank == 0:
        log.info("training launch finished at step %d", global_step)
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
