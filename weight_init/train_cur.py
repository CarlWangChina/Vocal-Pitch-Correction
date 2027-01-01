#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""audio_align_ace_rvq 训练入口: DDP 多卡, RVQ 码分类(CE) + f0 分类双目标。

从 audio_align_ace_melf0 热启动(transformer 主体 + f0 头完全对齐, 只换 code_embed 与
rvq_heads)。无判别器: RVQ 反量化恒落 on-manifold latent, drone 由码本约束解决, 不需要 GAN。

用法(热启动):
    torchrun --nproc_per_node=8 train.py --config config.yaml --warm-start
    # 或单卡冒烟:
    python train.py --config config.yaml --warm-start --ckpt <melf0 latest.pt>
"""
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

from dataset import RvqAlignDataset, collate, load_ids, load_npz, build_feature
from model import RvqAlignConfig, RvqAlignModel

log = logging.getLogger("train_rvq")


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


def code_loss(logits, targets, mask):
    """logits (B,T,Q,V), targets (B,T,Q), mask (B,T) True=pad -> 标量 CE。"""
    B, T, Q = targets.shape
    V = logits.shape[-1]
    tgt = targets.masked_fill(mask.unsqueeze(-1), -100)
    ce = F.cross_entropy(logits.reshape(-1, V), tgt.reshape(-1).long(), reduction="none")
    ce = ce.reshape(B, T, Q).masked_fill(mask.unsqueeze(-1), 0.0)
    denom = max(int((~mask).sum()), 1) * Q
    return ce.sum() / denom


def code_acc(logits, targets, mask):
    pred = logits.argmax(dim=-1)                      # (B,T,Q)
    ok = (pred == targets) & (~mask.unsqueeze(-1))
    return ok.sum().float() / ok.numel()


def f0_loss(logits, targets, mask):
    """logits (B,T,C), targets (B,T), mask (B,T) True=pad -> 标量帧级 CE。"""
    C = logits.shape[-1]
    tgt = targets.masked_fill(mask, -100)
    ce = F.cross_entropy(logits.reshape(-1, C), tgt.reshape(-1).long(), reduction="none")
    denom = max(int((~mask).sum()), 1)
    return ce.sum() / denom


def f0_acc(logits, targets, mask):
    pred = logits.argmax(dim=-1)                      # (B,T)
    ok = (pred == targets) & (~mask)
    return ok.sum().float() / max(int((~mask).sum()), 1)


def rvq_heads_loss(raw_model, h, codes_ori, mask, layer_w=None, l2_w=0.0,
                   codebook=None):
    """逐 RVQ 头算 CE, 不物化 (B,T,Q,V) 张量(省 ~4GB logits + ~4GB 梯度)。

    返回 (ce 逐头加权均值, acc 逐头均值, acc 逐头列表[长度 Q], l2)。每个头 logits (B,T,V),
    复用 f0_loss/f0_acc。layer_w: 长度 Q 的每层权重列表(已归一化到均值 1), None=等权(各 1/Q)。
    l2_w>0 时加一项 L2: ||Σ_q E_p[码字] − 真值码反量化 latent||²/D —— 推理读出用的是分布
    期望(soft, soft_decode_test.py 8 首实测: 换期望后余弦 0.715->0.837), 而 CE 只训
    "挑对那一个", 训练目标与读出不对齐。
    显存: l2 的 softmax (B,T,V) 每头 ~590MB, ×16 头留在图里必 OOM(24G 卡), 所以训练时
    逐头包 torch.utils.checkpoint —— 反传时重算前向(每头一个 Linear+softmax, 计算量可忽略),
    激活不存, batch 96 显存基本不变。
    """
    from torch.utils.checkpoint import checkpoint
    Q = raw_model.cfg.num_quantizers
    l2_on = l2_w > 0.0
    train_mode = h.requires_grad                      # eval(no_grad) 下直接算, 不必 checkpoint

    def head_terms(head, tgt_q, cb_q, w):
        # 单头的 (CE, 期望贡献, acc); l2_on 时 softmax 在图里 —— 由外层 checkpoint 免存激活
        logits_q = head(h)                            # (B,T,V)
        ce_q = f0_loss(logits_q, tgt_q, mask)
        acc_q = f0_acc(logits_q, tgt_q, mask)
        lat_q = torch.softmax(logits_q, dim=-1) @ cb_q if l2_on else None   # (B,T,D)
        return ce_q, lat_q, acc_q

    ce = 0.0
    accs = []
    lat_exp = 0.0
    for q in range(Q):
        w = 1.0 if layer_w is None else layer_w[q]
        tgt_q = codes_ori[..., q]
        cb_q = codebook[q].to(h.dtype) if l2_on else None
        if l2_on and train_mode:
            ce_q, lat_q, acc_q = checkpoint(head_terms, raw_model.rvq_heads[q],
                                            tgt_q, cb_q, w, use_reentrant=False)
        else:
            ce_q, lat_q, acc_q = head_terms(raw_model.rvq_heads[q], tgt_q, cb_q, w)
        ce = ce + w * ce_q
        if lat_q is not None:
            lat_exp = lat_exp + lat_q
        accs.append(acc_q.detach())
    if l2_on:
        lat_true = sum(codebook[q][codes_ori[..., q].long()] for q in range(Q))  # (B,T,D)
        diff = lat_exp - lat_true.to(lat_exp.dtype)
        l2 = (diff.double() ** 2).sum(dim=-1) / codebook.shape[-1]               # (B,T)
        l2 = l2.masked_fill(mask, 0.0).sum() / max(int((~mask).sum()), 1)
    else:
        l2 = torch.tensor(0.0)
    accs_t = torch.stack(accs).cpu()                   # (Q,) 一次同步
    return ce / Q, accs_t.mean().item(), accs_t.tolist(), l2


TEST_IDS = ["0ea06a3fba3cee29acd5f9c1b2a5a573", "2c1b2cdc9e6a7d0adbf4a0e0fb6bfe9d",
            "49c544f1537bcabcb88dfb38e20f87e3", "672380a7b9298c485414b978cebcfe8d",
            "84884cea70199080aff7c358b7d1da49", "a1fe20a8d419d9f9b6ac5b83148d725e",
            "bf4d1e7b7712e2ddd6556a808d228ce9", "dcb5b51d6a59f133e16d972d909d0d77"]


def infer_test_samples(model, cache_dir, out_dir, device, max_frames=750,
                       ot_route="outtune", ts_route="timeshift"):
    """对测试 id 跑一次自回归推理, 保存 RVQ 码 + f0 bin + 反量化 latent。"""
    m = model.module if hasattr(model, "module") else model   # DDP 解包
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ok = 0
    for sid in TEST_IDS:
        try:
            ts = load_npz(cache_dir, ts_route, sid)
            ot = load_npz(cache_dir, ot_route, sid)
            ori = load_npz(cache_dir, "ori", sid)
            if "rvq_codes" not in ori or "rvq_codes" not in ts or "rvq_codes" not in ot:
                log.warning("测试样本 %s 缺 rvq_codes, 跳过", sid)
                continue
            T = min(len(ts["ppg"]) // 2, len(ot["ppg"]) // 2,
                    ts["rvq_codes"].shape[1], ot["rvq_codes"].shape[1],
                    ori["rvq_codes"].shape[1], max_frames)
            # model25 融合缓存(ext): ppg 已是 25Hz, 直接就是帧数; 按「ppg 长 < 2*rvq 长」识别
            if len(ts["ppg"]) < 2 * ts["rvq_codes"].shape[1]:
                T = min(len(ts["ppg"]), len(ot["ppg"]),
                        ts["rvq_codes"].shape[1], ot["rvq_codes"].shape[1],
                        ori["rvq_codes"].shape[1], max_frames)
            feat_ts = torch.from_numpy(build_feature(ts, T)).float().unsqueeze(0).to(device)
            feat_ot = torch.from_numpy(build_feature(ot, T)).float().unsqueeze(0).to(device)
            codes_ts = torch.from_numpy(np.asarray(ts["rvq_codes"]).T[:T]).long().unsqueeze(0).to(device)
            codes_ot = torch.from_numpy(np.asarray(ot["rvq_codes"]).T[:T]).long().unsqueeze(0).to(device)
            codes, f0_bins, latent = m.generate(feat_ts, feat_ot, codes_ts, codes_ot)
            np.save(out_dir / f"{sid}_codes.npy", codes[0].cpu().numpy().astype(np.int16))
            np.save(out_dir / f"{sid}_f0_bins.npy", f0_bins[0].cpu().numpy().astype(np.int64))
            np.save(out_dir / f"{sid}_lat.npy", latent[0].cpu().numpy().astype(np.float32))
            ok += 1
        except Exception as e:  # noqa: BLE001
            log.warning("测试样本 %s 推理失败: %s", sid, e)
    log.info("已保存 %d/%d 个测试样本 codes+latent 到 %s", ok, len(TEST_IDS), out_dir)


def save_ckpt(model, opt, sched, step, epoch, cfg, path, rank):
    if rank != 0:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    m = model.module if hasattr(model, "module") else model
    state = {
        "model": m.state_dict(),
        "optimizer": opt.state_dict(),
        "scheduler": sched.state_dict() if sched else None,
        "step": step,
        "epoch": epoch,
        "config": cfg,
    }
    torch.save(state, tmp)
    os.replace(tmp, path)
    log.info("已保存 checkpoint: %s (step %d)", path, step)


# ---- loss 曲线 CSV (用户指令: 训练时把 loss 曲线保存为 csv) ----
def _loss_csv_path(ckpt_dir):
    return Path(ckpt_dir) / "loss_curve.csv"


def loss_csv_row(step, epoch, kind, loss, code, f0, l2, lr, ckpt_dir=None, header=False):
    """追加一行 loss 记录。kind = train/eval。

    多卡下只有 rank 0 调用; 文件按启动时间命名避免续训覆盖旧曲线。
    """
    import csv
    path = Path(ckpt_dir) if ckpt_dir else _LOSS_CSV
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or header
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["step", "epoch", "kind", "loss", "code_loss", "f0_loss",
                        "l2_loss", "lr"])
        w.writerow([step, epoch, kind, f"{loss:.6f}", f"{code:.6f}", f"{f0:.6f}",
                    f"{l2:.6f}", f"{lr:.3e}" if lr is not None else ""])


_LOSS_CSV = None  # main() 里按启动时间定


def load_ckpt(path, model, opt, sched, warm=False):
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
    return ck.get("step", 0), ck.get("epoch", 0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default="config.yaml")
    p.add_argument("--ckpt", type=str, default=None,
                   help="续训/热启动 checkpoint; --warm-start 且未给时用 config 的 warm_start_ckpt")
    p.add_argument("--warm-start", action="store_true",
                   help="热启动: 只加载模型权重(strict=False), 优化器/调度器从零")
    p.add_argument("--max-steps", type=int, default=None,
                   help="冒烟: 跑 N 步就提前结束(否则跑满 epochs)")
    p.add_argument("--ckpt-dir", type=str, default=None,
                   help="覆盖 config 的 ckpt_dir。冒烟测试**必须**给这个, 指到临时目录。")
    args = p.parse_args()

    rank, local_rank, world_size = setup_dist()
    logging.basicConfig(
        level=logging.INFO if rank == 0 else logging.WARNING,
        format=f"[rank{rank}] %(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    torch.manual_seed(cfg["train"]["seed"])
    np.random.seed(cfg["train"]["seed"])

    # 冒烟测试(--max-steps)会走到训练循环末尾那次无条件 save_ckpt(latest.pt)(见本文件末尾),
    # 2026-09-21 我用 --max-steps 2 冒烟时它把真实的 latest.pt(step11543) 覆盖成了 step3。
    # 所以这里硬性要求: 只要给了 --max-steps, 就必须显式指定 --ckpt-dir。
    if args.max_steps is not None and not args.ckpt_dir:
        p.error("--max-steps(冒烟)必须同时给 --ckpt-dir 指向临时目录 —— "
                "否则训练末尾的 save_ckpt 会覆盖真实 ckpt_dir 里的 latest.pt")

    root = Path(cfg["root"])
    cache_dir = Path(cfg["cache_dir"])
    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else Path(cfg["ckpt_dir"])
    if args.ckpt_dir:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    mc = cfg["model"]
    model_cfg = RvqAlignConfig(
        d_model=mc["d_model"], n_head=mc["n_head"],
        n_enc_layers=mc["n_enc_layers"], n_dec_layers=mc["n_dec_layers"],
        d_ff=mc["d_ff"], dropout=mc["dropout"],
        ppg_dim=mc["ppg_dim"], vec_dim=mc["vec_dim"], mel_dim=mc["mel_dim"],
        latent_dim=mc["latent_dim"],
        num_quantizers=mc["num_quantizers"], codebook_size=mc["codebook_size"],
        f0_bins=mc["f0_bins"],
        rope_base=mc["rope_base"], max_seq_len=mc["max_seq_len"],
        rvq_codebook_path=mc["rvq_codebook_path"],
    )

    dc = cfg["data"]
    chunk_frames = int(round(dc["chunk_s"] * dc["model_rate"]))   # 30 * 25 = 750

    train_ids, val_ids = load_ids(cfg["id_list"], dc["val_fraction"], cfg["train"]["seed"])
    ot_route = dc.get("ot_route", "outtune")
    ts_route = dc.get("ts_route", "timeshift")
    train_ds = RvqAlignDataset(train_ids, cache_dir, chunk_frames, is_train=True,
                               seed=cfg["train"]["seed"], ot_route=ot_route, ts_route=ts_route)
    val_ds = RvqAlignDataset(val_ids, cache_dir, chunk_frames, is_train=False,
                             seed=cfg["train"]["seed"], ot_route=ot_route, ts_route=ts_route)
    log.info("train %d, val %d, chunk_frames=%d, ot_route=%s ts_route=%s",
             len(train_ds), len(val_ds), chunk_frames, ot_route, ts_route)

    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank,
                                       shuffle=True, seed=cfg["train"]["seed"])
    train_loader = DataLoader(train_ds, batch_size=cfg["train"]["batch_size"],
                              sampler=train_sampler, num_workers=dc["num_workers"],
                              collate_fn=collate, pin_memory=dc["pin_memory"],
                              drop_last=True, persistent_workers=dc["num_workers"] > 0,
                              prefetch_factor=dc.get("prefetch_factor", 2))
    val_loader = DataLoader(val_ds, batch_size=cfg["train"]["batch_size"], shuffle=False,
                            num_workers=dc["num_workers"], collate_fn=collate,
                            pin_memory=dc["pin_memory"],
                            prefetch_factor=dc.get("prefetch_factor", 2))

    model = RvqAlignModel(model_cfg).cuda(local_rank)
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)
    raw_model = model.module if hasattr(model, "module") else model
    log.info("模型参数量 %.1fM", sum(p.numel() for p in model.parameters()) / 1e6)

    tr = cfg["train"]
    q_all = model_cfg.num_quantizers
    # RVQ 逐层权重: 显式列在 config 的 rvq_head_weights(长度必须 = Q, 顺序 = 层 0..Q-1)。
    # 每次启动归一化到和 = Q(即均值 1), 以保持与 f0_loss_weight 的量纲关系(rvq_heads_loss
    # 里还会 /Q)。没配 = 等权(各 1/Q)。
    # 依据: 逐层置零消融(ablate_rvq_layers.py)+ 听感(9 层复刻完人声, 之后只补高频细节) ->
    # 前 12 层正常加权, 尾部 4 层给很小的值(留小梯度防训死, 也便于后续增强)。
    hw = tr.get("rvq_head_weights")
    if hw:
        if len(hw) != q_all:
            p.error(f"rvq_head_weights 长度 {len(hw)} != num_quantizers {q_all}")
        raw = [float(x) for x in hw]
        s = sum(raw)
        if s <= 0 or any(x < 0 for x in raw):
            p.error(f"rvq_head_weights 必须为非负且和 > 0, 现在是 {hw}")
        layer_w = [x * q_all / s for x in raw]
        log.info("RVQ 层权重: config 原始值 %s", " ".join(f"{x:g}" for x in raw))
        log.info("RVQ 层权重: 归一化后(和=%d) %s", q_all,
                 " ".join(f"{x:.4f}" for x in layer_w))
        # "尾部" = 权重明显小于主层的那些层, 只作日志提示, 不影响计算
        small = [i for i, x in enumerate(raw) if x < max(raw) * 0.2]
        if small:
            share = 100.0 * sum(layer_w[i] for i in small) / q_all
            log.info("RVQ 层权重: 尾部层 %s 占码损失 %.2f%%",
                     ",".join(str(i) for i in small), share)
    elif any(k in tr for k in ("rvq_layer_decay", "rvq_active_layers", "rvq_tail_weight")):
        # 旧三键式写法仍兼容: 指数衰减 + 尾部小权重, 归一化到和 = Q
        decay = float(tr.get("rvq_layer_decay", 1.0))
        n_act = max(1, min(int(tr.get("rvq_active_layers", q_all)), q_all))
        tail_w = float(tr.get("rvq_tail_weight", 0.0))
        w = [decay ** q for q in range(n_act)] + [tail_w] * (q_all - n_act)
        _s = sum(w)
        layer_w = [x * q_all / _s for x in w]
        log.info("RVQ 层权重(旧式 decay/active/tail): 前 %d 层 decay=%.3f, 尾 %d 层 %g",
                 n_act, decay, q_all - n_act, tail_w)
        log.info("RVQ 层权重: 归一化后(和=%d) %s", q_all,
                 " ".join(f"{x:.4f}" for x in layer_w))
    else:
        layer_w = None
        log.info("RVQ 层权重: 未配置 = 等权(各 %.4f)", 1.0 / q_all)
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

    start_step, start_epoch = 0, 0
    ckpt_path = args.ckpt
    if args.warm_start and not ckpt_path:
        ckpt_path = tr.get("warm_start_ckpt")
    ckpt_path = ckpt_path or str(ckpt_dir / "latest.pt")
    if Path(ckpt_path).is_file():
        start_step, start_epoch = load_ckpt(ckpt_path, model, opt, sched, warm=args.warm_start)
        if args.warm_start:
            log.info("热启动自 %s (仅模型权重)", ckpt_path)
        else:
            log.info("续训自 %s (step %d, epoch %d)", ckpt_path, start_step, start_epoch)

    # loss 曲线 CSV: 按启动时间命名, 续训不覆盖旧曲线
    global _LOSS_CSV
    _LOSS_CSV = Path(ckpt_dir) / f"loss_curve_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    log.info("loss 曲线 -> %s", _LOSS_CSV)

    # "验证 loss 比上次更低才保留"的基准; best.pt 只在 eval 时刷新
    best_loss = float("inf")
    best_step = None

    model.train()
    global_step = start_step
    t0 = time.time()

    # 续跑(ckpt 的 epoch 已 >= epochs): 循环 range(start_epoch, epochs) 是空的, 训练
    # 直接结束。这种续跑里 epoch 计数已无意义(调度只看 global_step), 改为从 0 重新
    # 计轮, 跑到 --max-steps 为止。set_epoch 用真实 epoch 值(shuffle 种子不重样)。
    _epoch_base = start_epoch if start_epoch < tr["epochs"] else 0
    if _epoch_base != start_epoch:
        log.info("续跑: ckpt epoch %d 已达 epochs %d, 轮数从 0 重计, 跑到 --max-steps %s",
                 start_epoch, tr["epochs"], args.max_steps)

    for epoch in range(_epoch_base, _epoch_base + tr["epochs"]):
        train_sampler.set_epoch(epoch)
        for batch in train_loader:
            global_step += 1
            if args.max_steps and global_step > args.max_steps:
                break
            feat_ts = batch["feat_ts"].cuda(local_rank, non_blocking=True)
            feat_ot = batch["feat_ot"].cuda(local_rank, non_blocking=True)
            codes_ts = batch["codes_ts"].cuda(local_rank, non_blocking=True)
            codes_ot = batch["codes_ot"].cuda(local_rank, non_blocking=True)
            codes_ori = batch["codes_ori"].cuda(local_rank, non_blocking=True)
            f0_bins_ori = batch["f0_bins_ori"].cuda(local_rank, non_blocking=True)
            mask = batch["mask"].cuda(local_rank, non_blocking=True)

            h = raw_model._hidden(feat_ts, feat_ot, codes_ts, codes_ot, codes_ori,
                                  f0_bins_ori, enc_padding_mask=mask, dec_padding_mask=mask)
            ce, acc, accs, l2 = rvq_heads_loss(raw_model, h, codes_ori, mask, layer_w,
                                               l2_w=tr.get("rvq_soft_l2_weight", 0.0),
                                               codebook=raw_model.codebook)
            f0_logits = raw_model.f0_head(h)
            ce_f0 = f0_loss(f0_logits, f0_bins_ori, mask)
            acc_f0 = f0_acc(f0_logits, f0_bins_ori, mask)
            loss = ce + tr.get("f0_loss_weight", 1.0) * ce_f0 \
                + tr.get("rvq_soft_l2_weight", 0.0) * l2

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tr["grad_clip"])
            opt.step()
            sched.step()

            if global_step % tr["log_every"] == 0 and is_main(rank):
                lr = opt.param_groups[0]["lr"]
                el = time.time() - t0
                mem = torch.cuda.max_memory_allocated(local_rank) / 1e9
                accs_str = " ".join(f"{a:.3f}" for a in accs)
                log.info("step %d epoch %d/%d loss=%.4f acc=%.4f f0_acc=%.4f lr=%.2e mem=%.1fG %.1fs "
                         "l2=%.4f acc_l=[%s]",
                         global_step, epoch + 1, tr["epochs"], loss.item(), acc,
                         acc_f0.item(), lr, mem, el, float(l2), accs_str)
                loss_csv_row(global_step, epoch + 1, "train", float(loss.item()),
                             float(ce), float(ce_f0), float(l2), lr)

            if global_step % tr["save_every"] == 0:
                # 用户指令: 不按间隔存带编号的 step ckpt, 只维护 best(验证 loss 更低) + latest。
                save_ckpt(model, opt, sched, global_step, epoch, cfg,
                          ckpt_dir / "latest.pt", rank)

            if global_step % tr["eval_every"] == 0 and is_main(rank):
                model.eval()
                with torch.no_grad():
                    tot, tot_f0, tot_l2, n = 0.0, 0.0, 0.0, 0
                    accs_tot = [0.0] * raw_model.cfg.num_quantizers
                    for vb in val_loader:
                        codes_v = vb["codes_ori"].cuda(local_rank)
                        f0_v = vb["f0_bins_ori"].cuda(local_rank)
                        m = vb["mask"].cuda(local_rank)
                        h = raw_model._hidden(vb["feat_ts"].cuda(local_rank),
                                              vb["feat_ot"].cuda(local_rank),
                                              vb["codes_ts"].cuda(local_rank),
                                              vb["codes_ot"].cuda(local_rank),
                                              codes_v, f0_v)
                        ce_v, _, accs_v, l2_q = rvq_heads_loss(
                            raw_model, h, codes_v, m, layer_w,
                            l2_w=tr.get("rvq_soft_l2_weight", 0.0),
                            codebook=raw_model.codebook)
                        ce_f0_v = f0_loss(raw_model.f0_head(h), f0_v, m)
                        tot += ce_v.item() * m.shape[0]
                        for q in range(raw_model.cfg.num_quantizers):
                            accs_tot[q] += accs_v[q] * m.shape[0]
                        tot_f0 += ce_f0_v.item() * m.shape[0]
                        tot_l2 += float(l2_q) * m.shape[0]
                        n += m.shape[0]
                v_code = tot / max(1, n)
                v_f0 = tot_f0 / max(1, n)
                v_l2 = tot_l2 / max(1, n)
                # 综合验证 loss = 与训练同构(code + f0 + l2), "上次更低"的比较基准
                v_loss = v_code + tr.get("f0_loss_weight", 1.0) * v_f0 \
                    + tr.get("rvq_soft_l2_weight", 0.0) * v_l2
                accs_mean = [a / max(1, n) for a in accs_tot]
                accs_str = " ".join(f"{a:.3f}" for a in accs_mean)
                loss_csv_row(global_step, epoch + 1, "eval", v_loss, v_code, v_f0, v_l2, None)
                log.info("eval code loss=%.4f f0 loss=%.4f acc_l=[%s] l2=%.4f v_loss=%.4f best=%.4f@step%s",
                         v_code, v_f0, accs_str, v_l2, v_loss,
                         best_loss if best_loss < float("inf") else float("nan"),
                         best_step if best_step else "-")
                if v_loss < best_loss:
                    best_loss, best_step = v_loss, global_step
                    save_ckpt(model, opt, sched, global_step, epoch, cfg,
                              ckpt_dir / "best.pt", rank)
                    log.info("验证 loss 新低 -> 已保存 best.pt (step %d)", global_step)
                infer_test_samples(model, cache_dir,
                                   Path(cfg["root"]) / "test_output" / "audio_align_ace_rvq" / str(global_step),
                                   f"cuda:{local_rank}", ot_route=ot_route, ts_route=ts_route)
                torch.cuda.empty_cache()
                model.train()

        if args.max_steps and global_step >= args.max_steps:
            break

    save_ckpt(model, opt, sched, global_step, start_epoch + tr["epochs"], cfg,
              ckpt_dir / "latest.pt", rank)
    log.info("训练结束")
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
