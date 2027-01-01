#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PitchDiT 训练: flow matching（v = noise - data），torchrun 多卡（P40 8×24G）。

启动（供 README/run_train.sh，暂不执行）:
  torchrun --nproc_per_node=8 -m pitchdit.train --config configs/pitchdit.yaml

关键点:
  - P40 = CC 6.1: 无 bf16，用 fp32（amp 关闭，grad checkpointing 开）
  - 条件 dropout 在 build_ctx 内（cfg.p_flat_drop / p_f0_null）
  - 验证: 固定噪声 + 固定 t∈{0.25,0.5,0.75} 的 v-loss + f0 追踪指标由
    独立 eval 脚本算（train 内只做 loss 监控，避免拉长单步）
  - save: latest.pt / best.pt 双 ckpt 惯例
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from .dataset import PitchDiTDataset, collate
from .dit_wrapper import PitchDiT, PitchDiTConfig


def load_yaml(p):
    import yaml
    with open(p) as f:
        return yaml.safe_load(f)


def _float(x):
    """yaml 里 2e-5 会被解析成字符串（YAML 1.1 科学计数法的坑），强转。"""
    return float(x) if isinstance(x, str) else x


def make_cfg(mc, tc):
    return PitchDiTConfig(
        turbo_dir=mc["turbo_dir"], d_model=mc["d_model"], n_layers=mc["n_layers"],
        patch_size=mc["patch_size"], latent_dim=mc["latent_dim"], ctx_ch=mc["ctx_ch"],
        enc_dim=mc["enc_dim"], f0_pack_ch=mc.get("f0_pack_ch", 31),
        p_flat_drop=tc.get("p_flat_drop", 0.10), p_f0_null=tc.get("p_f0_null", 0.05),
    )


def flow_loss(model_out, noise, data):
    v_target = noise - data
    return torch.nn.functional.mse_loss(model_out, v_target)


def ddp_setup():
    if "RANK" in os.environ:
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        local = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local)
        dev = f"cuda:{local}"
    else:
        rank, dev = 0, "cuda:0"
    return rank, dev


def set_train_scope(model: PitchDiT, scope: str):
    """scope='cond': 冻结 trunk, 只训 条件注入 + cross-attn + proj_out（默认）。

    P40 24G fp32 实测（bench_step, 2026-11-16）: full AdamW OOM——
    1.575B×(4+4+8)B = 25.2G 超 24G。cond 范围（k/v_proj + norm + adapter + proj_out）:
      24 层 × 2×(2048×512 kv) × 4B ≈ 0.21G + adapter/proj_out ≈ 0.03G ≈ 0.24G 可训。
    scope='full' 仅供 48G+ 卡使用（或加 bitsandbytes 8bit 优化器后另测）。
    注意模块名是 cross_attn（非 cross_attention）, GQA: num_key_value_heads=8。
    """
    for p in model.parameters():
        p.requires_grad_(False)
    grp = []
    grp += list(model.adapter.parameters())
    grp += list(model.decoder.proj_out.parameters())
    for layer in model.decoder.layers:
        attn = getattr(layer, "cross_attn", None)
        if attn is None:
            continue
        grp += [p for n, p in attn.named_parameters()
                if ("k_proj" in n or "v_proj" in n or "_norm" in n)]
    for p in grp:
        p.requires_grad_(True)
    return grp


def main():
    import torch.multiprocessing as _mp
    try:
        _mp.set_sharing_strategy("file_system")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pitchdit.yaml")
    ap.add_argument("--timing-test", action="store_true")
    ap.add_argument("--resume-from", default="",
                    help="latest.pt 路径; 恢复 model/ema/opt/sched/step 继续训")
    args = ap.parse_args()
    conf = load_yaml(args.config)
    mc, tc, dc = conf["model"], conf["train"], conf["data"]

    rank, dev = ddp_setup()
    is_main = rank == 0
    out = Path(tc["out_dir"]); out.mkdir(parents=True, exist_ok=True)

    cfg = make_cfg(mc, tc)
    model = PitchDiT(cfg)
    model.load_turbo_decoder(mc["turbo_dir"])
    model = model.to(dev)
    trainable = set_train_scope(model, tc.get("scope", "cond"))
    n_params = sum(p.numel() for p in model.decoder.parameters()) / 1e6
    if is_main:
        print(json.dumps({"d_params_M": round(n_params, 1),
                          "trainable_M": round(sum(p.numel() for p in trainable) / 1e6, 2),
                          "adapter_M": round(sum(p.numel() for p in model.adapter.parameters()) / 1e6, 2),
                          "scope": tc.get("scope", "cond")}), flush=True)

    dmodel = DDP(model, device_ids=[int(dev.split(":")[1])],
                 find_unused_parameters=True) if dist.is_initialized() else model

    ds = PitchDiTDataset(dc["root"], dc["ids_file"], int(tc["win_latent"]),
                         val=False, val_fraction=_float(dc["val_fraction"]))
    val_ds = PitchDiTDataset(dc["root"], dc["ids_file"], int(tc["win_latent"]),
                             val=True, val_fraction=_float(dc["val_fraction"]))
    dl = DataLoader(ds, batch_size=int(tc["batch_gpu"]), shuffle=True,
                    collate_fn=collate, num_workers=int(tc.get("num_workers", 4)),
                    drop_last=True, pin_memory=True, persistent_workers=True,
                    prefetch_factor=int(tc.get("prefetch_factor", 2)))
    # num_workers=0: val 用 list(val_dl) 每次新建迭代器, 带 worker 会跨 val 步泄露 fd
    # (7 rank 各自 ulimit 1024 -> Too many open files, b12 13:43 事故)
    val_dl = DataLoader(val_ds, batch_size=1, shuffle=False,
                        collate_fn=collate, num_workers=0)

    opt = torch.optim.AdamW(
        [{"params": trainable, "lr": _float(tc["lr"])}],
        weight_decay=_float(tc["wd"]))
    steps = int(tc["steps"])

    def lr_lambda(s):
        if s < tc["warmup"]:
            return s / max(1, tc["warmup"])
        p = (s - tc["warmup"]) / max(1, steps - tc["warmup"])
        return 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    # EMA 只存可训参数（冻结 trunk 不需要 EMA; 0.24G fp32 便宜）
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()
           if v.requires_grad}

    def ema_update(decay):
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if k not in ema:
                    continue          # 只 EMA 可训参数
                if v.dtype.is_floating_point:
                    ema[k].mul_(decay).add_(v.detach(), alpha=1 - decay)
                else:
                    ema[k] = v.detach().clone()

    best = float("inf")
    step = 0
    t0 = time.time()
    if args.resume_from and is_main is not None and Path(args.resume_from).exists():
        ck = torch.load(args.resume_from, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(ck["model"], strict=False)
        if is_main:
            print(json.dumps({"resume": args.resume_from, "ckpt_step": ck.get("step"),
                              "missing": len(missing), "unexpected": len(unexpected)}), flush=True)
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        if "sched" in ck:
            sched.load_state_dict(ck["sched"])
        if "ema" in ck:
            for k in list(ema.keys()):
                if k in ck["ema"]:
                    ema[k].copy_(ck["ema"][k])
        step = int(ck.get("step", 0))
        t0 = time.time()
        if is_main:
            print(json.dumps({"resumed_to_step": step}), flush=True)
    log_f = open(out / "train.log", "a") if is_main else None
    rng = np.random.default_rng(2026)

    def log(obj):
        if is_main:
            log_f.write(json.dumps(obj) + "\n"); log_f.flush()

    max_steps = 6 if args.timing_test else steps
    while step < max_steps:
        for batch in dl:
            step += 1
            if step > max_steps:
                break
            ori = batch["ori_latent"].to(dev, non_blocking=True)
            flat = batch["flat_latent"].to(dev, non_blocking=True)
            pack = batch["f0_pack"].to(dev, non_blocking=True)
            mask = batch["chunk_mask"].to(dev, non_blocking=True)

            # 条件 dropout 在 latent/pack 层做（保持 wrapper 纯净）
            B = flat.shape[0]
            drop_full = (torch.rand(B, device=dev) < cfg.p_flat_drop)
            drop_f0 = (torch.rand(B, device=dev) < cfg.p_f0_null)
            flat_in = torch.where(drop_full[:, None, None],
                                  torch.zeros_like(flat), flat)
            pack_in = torch.where((drop_full | drop_f0)[:, None, None],
                                  torch.zeros_like(pack), pack)

            noise = torch.randn_like(ori)
            # t 采样：默认 logit-normal（集中在 0.2-0.8，推理时 turbo 表从 t=1 起步是外推）。
            # t_sampler=wide: 混入均匀分布让 t>0.9 也有 5%+ 覆盖，端到端对齐采样调度。
            if tc.get("t_sampler", "lognormal") == "wide":
                u = torch.rand(B, device=dev)
                t_ln = torch.sigmoid(torch.randn(B, device=dev))
                t = torch.where(torch.rand(B, device=dev) < float(tc.get("t_uniform_frac", 0.3)),
                                u, t_ln)
            else:
                t = torch.sigmoid(torch.randn(B, device=dev))
            t_ = t.view(-1, 1, 1)
            x_t = t_ * noise + (1 - t_) * ori
            pred = dmodel(x_t, t, flat_in, pack_in, mask)
            loss = flow_loss(pred, noise, ori)
            loss = loss / tc["grad_accum"]
            loss.backward()
            if step % tc["grad_accum"] == 0:
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                ema_update(tc["ema"])

            if step % int(tc["log_every"]) == 0 and is_main:
                log({"step": step, "loss": round(float(loss) * tc["grad_accum"], 5),
                     "gn": round(float(gn), 3),
                     "lr": round(sched.get_last_lr()[0], 8),
                     "elapsed": round(time.time() - t0, 1)})

            if (step % int(tc["val_every"]) == 0) and not args.timing_test:
                model.eval()
                vloss = []
                with torch.no_grad():
                    for vb in list(val_dl)[:4]:
                        v_ori = vb["ori_latent"].to(dev)
                        v_flat = vb["flat_latent"].to(dev)
                        v_pack = vb["f0_pack"].to(dev)
                        v_mask = vb["chunk_mask"].to(dev)
                        v_t = torch.full((v_ori.shape[0],), 0.5, device=dev)
                        v_noise = torch.randn_like(v_ori)
                        v_xt = 0.5 * v_noise + 0.5 * v_ori
                        v_pred = model(v_xt, v_t, v_flat, v_pack, v_mask)
                        vloss.append(float(flow_loss(v_pred, v_noise, v_ori)))
                model.train()
                vl = float(np.mean(vloss))
                log({"step": step, "val_loss": round(vl, 5)})
                if is_main and vl < best:
                    best = vl
                    torch.save({"model": model.state_dict(), "step": step,
                                "val_loss": vl, "cfg": vars(cfg)},
                               out / "best.pt")

            if step % int(tc["save_every"]) == 0 and is_main:
                torch.save({"model": model.state_dict(), "ema": ema,
                            "step": step, "opt": opt.state_dict(),
                            "sched": sched.state_dict()}, out / "latest.pt")

            if args.timing_test and step >= max_steps:
                wall = (time.time() - t0) / max_steps
                if is_main:
                    print(json.dumps({"timing_sec_per_step": round(wall, 2),
                                      "steps_per_day_8gpu": int(86400 / wall)}), flush=True)
                return

    if is_main:
        torch.save({"model": model.state_dict(), "ema": ema, "step": steps,
                    "cfg": vars(cfg)}, out / "latest.pt")
        log({"done": True, "best_val": best})


if __name__ == "__main__":
    main()
