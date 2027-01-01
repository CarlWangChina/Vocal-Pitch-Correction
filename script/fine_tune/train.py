#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ACE-Step 单机多卡 LoRA 微调（结构音频 + 音色音频 + 目标音频 + 歌词）

四个数据集目录通过 YAML 配置（见 config.yaml）：

    structure_audio  结构音频 (data/audio_svc)      —— 内容/结构 (src latents -> FSQ tokenize -> context)
    timbre_audio     音色音频 (data/audio_outtune)   —— 音色 (timbre encoder 的 reference audio)
    target_audio     目标音频 (data/audio_ori)       —— 训练真值 (flow-matching 的 x0)
    lyric            歌词     (data/lyric)           —— 带时间戳的 .ksc 文件

配对规则：四个文件里任意一个缺失就跳过该数据点。
切片规则：按 .ksc 每行的时间戳对三份音频切片，每个切片 = 一条训练数据，和该切片歌词一起训练。
结构音频配对：每个 epoch 取第 ``epoch % N`` 个结构文件，保证每个结构变体都被用到（round-robin）。

流程分两阶段（同一个文件，两个模式）：

    # 1) 预处理：VAE 编码 + 歌词解析 -> 每首歌一个 cache/*.pt（按 GPU 分片）
    torchrun --nproc_per_node=8 train.py --config config.yaml --preprocess

    # 2) 训练：torchrun + DDP，LoRA 微调，rank0 保存 adapter
    torchrun --nproc_per_node=8 train.py --config config.yaml

单卡跑（world_size=1）时直接用 ``python train.py ...`` 即可，DDP 会自动降级为单进程。
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler
import yaml

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s")
logger = logging.getLogger("finetune")

TARGET_SR = 48000
FRAMES_PER_SEC = 25  # VAE latent rate at 48 kHz (1920x downsample)

# torchrun / DDP 环境变量
RANK = int(os.environ.get("RANK", 0))
LOCAL_RANK = int(os.environ.get("LOCAL_RANK", 0))
WORLD_SIZE = int(os.environ.get("WORLD_SIZE", 1))


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------


def log(msg: str) -> None:
    logger.info("[R%d/%d] %s", RANK, WORLD_SIZE, msg)


def resolve_dtype(precision: str) -> torch.dtype:
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}.get(
        precision, torch.bfloat16
    )


def _setup_distributed() -> None:
    """torchrun 环境下初始化 NCCL；单进程（未用 torchrun）时跳过。"""
    if WORLD_SIZE <= 1:
        return
    dist.init_process_group(backend="nccl", device_id=torch.device(f"cuda:{LOCAL_RANK}"))
    torch.cuda.set_device(LOCAL_RANK)


def _cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# YAML 配置
# ---------------------------------------------------------------------------


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    # 相对路径基准：优先用 root（默认项目根目录），否则配置文件所在目录
    config_dir = Path(path).resolve().parent
    root = cfg.get("root")
    if root:
        rp = Path(str(root))
        if not rp.is_absolute():
            rp = config_dir / rp
        cfg["_base"] = str(rp)
    else:
        cfg["_base"] = str(config_dir)
    return cfg


def _resolve(base: str, p: str) -> Path:
    path = Path(p)
    if not path.is_absolute():
        path = Path(base) / path
    return path


def get(cfg: Dict[str, Any], *keys: str, default: Any = None) -> Any:
    cur: Any = cfg
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


# ---------------------------------------------------------------------------
# KSC 歌词解析
# ---------------------------------------------------------------------------

_KSC_RE = re.compile(r"karaoke\.add\(\s*'([^']+)'\s*,\s*'([^']+)'\s*,\s*'([^']*)'")


def _parse_time(t: str) -> float:
    """'MM:SS.mmm' 或 'H:MM:SS.mmm' -> 秒"""
    parts = t.strip().split(":")
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    return 0.0


def parse_ksc(text: str) -> List[Tuple[float, float, str]]:
    """返回 [(start_sec, end_sec, lyric_text), ...]，跳过无法解析的行。

    lyric_text 由 '[字][字]...' 拼接而成；间奏标记 '[MM]' 会被解析为空/特殊字符，
    是否跳过由调用方根据 skip_instrumental 决定。
    """
    segments: List[Tuple[float, float, str]] = []
    for line in text.splitlines():
        m = _KSC_RE.search(line)
        if not m:
            continue
        start, end, raw = m.group(1), m.group(2), m.group(3)
        lyric = "".join(re.findall(r"\[([^\]]*)\]", raw))
        segments.append((_parse_time(start), _parse_time(end), lyric))
    return segments


# ---------------------------------------------------------------------------
# 数据配对
# ---------------------------------------------------------------------------


def collect_songs(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """收集四文件配对。任一缺失即跳过。返回 [{id, target, timbre, lyric, structs}]。

    主键取 target_audio（audio_ori，ground truth）；逐个检查 timbre / lyric / 结构目录。
    """
    base = cfg["_base"]
    data = cfg["data"]
    struct_dir = _resolve(base, data["structure_audio"])
    timbre_dir = _resolve(base, data["timbre_audio"])
    target_dir = _resolve(base, data["target_audio"])
    lyric_dir = _resolve(base, data["lyric"])

    target_ext = data.get("target_ext", ".mp3")
    timbre_ext = data.get("timbre_ext", ".m4a")
    struct_ext = data.get("structure_ext", ".m4a")
    lyric_ext = data.get("lyric_ext", ".ksc")

    songs: List[Dict[str, Any]] = []
    for target_path in sorted(target_dir.glob(f"*{target_ext}")):
        sid = target_path.stem
        timbre = timbre_dir / f"{sid}{timbre_ext}"
        lyric = lyric_dir / f"{sid}{lyric_ext}"
        struct_sub = struct_dir / sid

        if not timbre.is_file():
            continue
        if not lyric.is_file():
            continue
        if not struct_sub.is_dir():
            continue
        struct_files = sorted(struct_sub.glob(f"*{struct_ext}"))
        if not struct_files:
            continue

        songs.append(
            {
                "id": sid,
                "target": str(target_path),
                "timbre": str(timbre),
                "lyric": str(lyric),
                "structs": [str(p) for p in struct_files],
            }
        )

    # 可选：限制歌曲数量（冒烟测试 / 小规模验证用）
    limit = cfg.get("limit")
    if limit:
        songs = songs[: int(limit)]
    return songs


# ---------------------------------------------------------------------------
# 音频加载 + VAE 编码
# ---------------------------------------------------------------------------


def _load_audio_stereo(path: str, max_duration: float) -> torch.Tensor:
    """用 ffmpeg 解码任意格式（mp3 / m4a(AAC) / flac / wav）到 48kHz 双声道 float32。

    libsndfile 不支持 AAC/m4a，故统一走 ffmpeg 子进程解码到 PCM 管道，一步完成
    解码 + 重采样 + 声道转换，不依赖 torchcodec。返回 [2, S] float32。
    """
    import subprocess

    import numpy as np

    cmd = [
        "ffmpeg", "-v", "error",
        "-t", f"{max_duration:.3f}",
        "-i", path,
        "-f", "f32le", "-ac", "2", "-ar", str(TARGET_SR),
        "-",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg 解码失败 {path}: {proc.stderr.decode(errors='replace')[:300]}"
        )
    data = np.frombuffer(proc.stdout, dtype=np.float32).reshape(-1, 2)
    audio = torch.from_numpy(data.T.copy()).contiguous()  # [2, S]（copy 得到可写数组）
    if audio.shape[1] == 0:
        raise RuntimeError(f"空音频 {path}")
    return audio


def encode_audio_to_latents(vae, path: str, max_duration: float, dtype: torch.dtype) -> torch.Tensor:
    """加载音频并 VAE 编码 -> [T, 64]（CPU）。"""
    from acestep.training_v2.preprocess_vae import tiled_vae_encode

    audio = _load_audio_stereo(path, max_duration).unsqueeze(0)  # [1, 2, S]
    with torch.no_grad():
        latents = tiled_vae_encode(vae, audio, dtype)  # [1, T, 64]
    return latents.squeeze(0).detach().cpu()  # [T, 64]


# ---------------------------------------------------------------------------
# 预处理阶段（VAE 编码 + 歌词解析 -> cache/*.pt）
# ---------------------------------------------------------------------------


def _seconds_to_frame(sec: float, total_frames: int) -> int:
    return max(0, min(total_frames, int(round(sec * FRAMES_PER_SEC))))


def preprocess(cfg: Dict[str, Any]) -> None:
    from acestep.training_v2.model_loader import load_vae, unload_models

    songs = collect_songs(cfg)
    log(f"收集到 {len(songs)} 首四文件配对歌曲")

    training = cfg["training"]
    cache_dir = _resolve(cfg["_base"], training.get("cache", "cache"))
    max_duration = float(training.get("max_duration", 300.0))
    min_seconds = float(cfg.get("slice", {}).get("min_seconds", 1.0))
    skip_instrumental = bool(cfg.get("slice", {}).get("skip_instrumental", True))

    device = f"cuda:{LOCAL_RANK}" if torch.cuda.is_available() else "cpu"
    dtype = resolve_dtype(cfg.get("model", {}).get("precision", "bf16"))
    checkpoint = cfg["model"]["checkpoint"]

    log(f"加载 VAE（checkpoint={checkpoint}, device={device}）...")
    vae = load_vae(checkpoint, device, cfg.get("model", {}).get("precision", "bf16"))

    cache_dir.mkdir(parents=True, exist_ok=True)

    # 按 rank 分片，避免重复编码
    my_songs = songs[RANK::WORLD_SIZE]
    log(f"本 rank 负责 {len(my_songs)} 首（shard {RANK}/{WORLD_SIZE}）")

    counts: Dict[str, int] = {}
    for i, song in enumerate(my_songs):
        sid = song["id"]
        out_path = cache_dir / f"{sid}.pt"
        if out_path.exists():
            continue

        try:
            target = encode_audio_to_latents(vae, song["target"], max_duration, dtype)  # [Tt, 64]
            refer = encode_audio_to_latents(vae, song["timbre"], max_duration, dtype)   # [Tr, 64]

            structs: List[torch.Tensor] = []
            for sp in song["structs"]:
                structs.append(encode_audio_to_latents(vae, sp, max_duration, dtype))

            ksc_text = Path(song["lyric"]).read_text(encoding="utf-8", errors="replace")
            raw_segments = parse_ksc(ksc_text)

            Tt = target.shape[0]
            segments: List[Dict[str, Any]] = []
            for start_s, end_s, lyric_text in raw_segments:
                if skip_instrumental and (not lyric_text or lyric_text.strip().upper() == "MM"):
                    continue
                if end_s - start_s < min_seconds:
                    continue
                sf_ = _seconds_to_frame(start_s, Tt)
                ef = _seconds_to_frame(end_s, Tt)
                if ef <= sf_:
                    continue
                segments.append({"start": sf_, "end": ef, "lyric": lyric_text})

            if not segments:
                log(f"[{sid}] 无有效歌词切片，跳过")
                continue

            torch.save(
                {
                    "target": target,
                    "refer": refer,
                    "structs": structs,  # list[T, 64]
                    "struct_ids": [Path(p).stem for p in song["structs"]],
                    "segments": segments,
                },
                out_path,
            )
            counts[sid] = len(segments)
            if (i + 1) % 20 == 0 or i == len(my_songs) - 1:
                log(f"[{sid}] 完成 ({i + 1}/{len(my_songs)})，{len(segments)} 段，structs={len(structs)}")
        except Exception as e:  # noqa: BLE001
            log(f"[{sid}] 预处理失败：{e!r}")

    # 写本 rank 的片段数清单（训练阶段据此估算总步数，避免重新加载所有 .pt）
    manifest = cache_dir / f"_manifest_rank{RANK}.json"
    manifest.write_text(json.dumps(counts), encoding="utf-8")

    unload_models(vae)
    _cleanup_distributed()
    log(f"预处理完成（本 rank 缓存 {len(counts)} 首）")


# ---------------------------------------------------------------------------
# 训练阶段
# ---------------------------------------------------------------------------


class SongDataset(Dataset):
    """每首歌一个样本，加载其 cache/*.pt（含 target/refer/structs/segments）。"""

    def __init__(self, cache_dir: Path, song_ids: List[str]):
        self.cache_dir = cache_dir
        self.song_ids = song_ids

    def __len__(self) -> int:
        return len(self.song_ids)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sid = self.song_ids[idx]
        data = torch.load(self.cache_dir / f"{sid}.pt", weights_only=True)
        data["id"] = sid
        return data


def _encode_lyrics_batch(
    text_encoder, tokenizer, lyrics: List[str], device: torch.device, dtype: torch.dtype
) -> Tuple[torch.Tensor, torch.Tensor]:
    """批量歌词 -> (lyric_hidden_states [B,512,D], lyric_attention_mask [B,512])，在 GPU 上。

    等价于 preprocess_lyrics.encode_lyrics 的 batch 版：tokenizer 直接吃 list 得到
    [B,512] 的 input_ids，再只走 embed_tokens（不做完整前向）。
    """
    inputs = tokenizer(
        lyrics,
        padding="max_length",
        max_length=512,
        truncation=True,
        return_tensors="pt",
    )
    input_ids = inputs.input_ids.to(device)
    lyric_mask = inputs.attention_mask.to(device).to(dtype)
    with torch.no_grad():
        lyric_hs = text_encoder.embed_tokens(input_ids).to(dtype)
    return lyric_hs, lyric_mask


def _run_batch(
    model,
    items: List[Dict[str, Any]],
    text_hs: torch.Tensor,
    text_mask: torch.Tensor,
    tokenizer,
    text_encoder,
    silence_latent: torch.Tensor,
    pool_window_size: int,
    device: torch.device,
    dtype: torch.dtype,
    cfg_ratio: float,
    autocast_ctx,
) -> Tuple[Optional[torch.Tensor], int]:
    """把一个 batch 的切片（长度不一）打包成对齐的 batch 前向，返回 (loss, B)。

    - target / src 各自对齐到 pool_window_size 倍数，再 pad 到 batch 内公共长度 T；
    - attention_mask 标记有效位置（1=有效，0=padding），chunk_masks 在 padding 处置 0；
    - 每样本一个 refer chunk，`refer_audio_order_mask = arange(B)`；
    - 全局文本条件 expand 到 B；歌词批量编码。
    返回的 loss 未除以 grad_accum（由调用方处理）；items 全过短时返回 (None, B)。
    """
    B = len(items)
    pool = pool_window_size

    # 各自对齐到 pool 倍数，取 batch 内公共长度
    T_i = [
        (min(it["t"].shape[0], it["src"].shape[0]) // pool) * pool for it in items
    ]
    T = max(T_i)
    if T < pool:
        return None, B

    t_list, src_list, ref_list, mask_list, chunk_list = [], [], [], [], []
    for it, Ti in zip(items, T_i):
        t = it["t"][:Ti]
        s = it["src"][:Ti]
        pad = T - Ti
        if pad > 0:
            t = F.pad(t, (0, 0, 0, pad))
            s = F.pad(s, (0, 0, 0, pad))
        t_list.append(t.unsqueeze(0))
        src_list.append(s.unsqueeze(0))

        m = torch.ones(T, dtype=dtype)
        c = torch.ones(T, 64, dtype=dtype)
        if pad > 0:
            m[Ti:] = 0.0
            c[Ti:] = 0.0
        mask_list.append(m.unsqueeze(0))
        chunk_list.append(c.unsqueeze(0))

        ref_list.append(it["ref"].unsqueeze(0))  # [1, Lr, 64]

    t = torch.cat(t_list).to(device=device, dtype=dtype)          # [B, T, 64]
    src = torch.cat(src_list).to(device=device, dtype=dtype)      # [B, T, 64]
    attn_mask = torch.cat(mask_list).to(device=device, dtype=dtype)   # [B, T]
    chunk_masks = torch.cat(chunk_list).to(device=device, dtype=dtype)  # [B, T, 64]

    # refer 打包：pad 到公共长度，每个样本一个 chunk
    T_ref = max(r.shape[1] for r in ref_list)
    ref_padded = []
    for r in ref_list:
        pad = T_ref - r.shape[1]
        if pad > 0:
            r = F.pad(r, (0, 0, 0, pad))
        ref_padded.append(r)
    refer_packed = torch.cat(ref_padded).to(device=device, dtype=dtype)   # [B, T_ref, 64]
    refer_order = torch.arange(B, device=device, dtype=torch.long)        # [B]

    lyric_hs, lyric_mask = _encode_lyrics_batch(
        text_encoder, tokenizer, [it["lyric"] for it in items], device, dtype
    )

    text_hs_b = text_hs.repeat(B, 1, 1)      # [B, 256, D]
    text_mask_b = text_mask.repeat(B, 1)     # [B, 256]

    with autocast_ctx:
        out = model.forward(
            hidden_states=t,
            attention_mask=attn_mask,
            text_hidden_states=text_hs_b,
            text_attention_mask=text_mask_b,
            lyric_hidden_states=lyric_hs,
            lyric_attention_mask=lyric_mask,
            refer_audio_acoustic_hidden_states_packed=refer_packed,
            refer_audio_order_mask=refer_order,
            src_latents=src,
            chunk_masks=chunk_masks,
            is_covers=torch.ones(B, dtype=torch.long, device=device),
            silence_latent=silence_latent,
            cfg_ratio=cfg_ratio,
        )
    return out["diffusion_loss"].float(), B


def _slice_segment(
    target_all: torch.Tensor,
    refer_all: torch.Tensor,
    struct: torch.Tensor,
    seg: Dict[str, Any],
    pool_window_size: int,
) -> Dict[str, Any]:
    """把一段歌词切片的三个音频切成一个 item（CPU 上的 [L,64] 张量），从不返回 None。

    音色/结构音频可能比目标短，这里一律 clamp / pad 到有效长度，而不是跳过整段。
    这样每个 rank 每个 epoch 产出的 item 数严格等于 manifest 里的片段数，保证 DDP 各 rank
    的 backward() 次数一致（否则会触发 NCCL allreduce 超时死锁）。
    """
    s, e = int(seg["start"]), int(seg["end"])
    lyric = seg["lyric"]

    t = target_all[s:e]      # [L, 64]（s/e 相对 target 长度，恒 >= 1 帧）
    src = struct[s:e]        # [L', 64]（struct 可能更短，切片自动 clamp）

    # 音色音频可能比目标短：clamp 到其自身长度；完全落在其长度之外时退化为末尾 1 帧
    s_r = min(s, refer_all.shape[0])
    e_r = min(e, refer_all.shape[0])
    if e_r <= s_r:
        s_r = max(0, refer_all.shape[0] - 1)
        e_r = refer_all.shape[0]
    ref = refer_all[s_r:e_r]  # [>=1, 64]

    # 对齐到 pool_window_size 倍数；不足则 pad 到 pool（不跳过）
    L = min(t.shape[0], src.shape[0])
    Ti = max(pool_window_size, (L // pool_window_size) * pool_window_size)
    if t.shape[0] < Ti:
        t = F.pad(t, (0, 0, 0, Ti - t.shape[0]))
    else:
        t = t[:Ti]
    if src.shape[0] < Ti:
        src = F.pad(src, (0, 0, 0, Ti - src.shape[0]))
    else:
        src = src[:Ti]
    return {"t": t, "src": src, "ref": ref, "lyric": lyric}


def info(cfg: Dict[str, Any], nproc: Optional[int] = None) -> None:
    """只做训练计划估算，不加载模型（快速预检）。

    打印训练/验证集划分、每 rank 段数、每 epoch 步数、验证频率与每次验证的歌数，
    用于在正式训练前预估总步数和验证开销。
    用法：`python train.py --config config.yaml --info [--nproc 8]`（--nproc 按 N 卡计算）。
    """
    training = cfg["training"]
    cache_dir = _resolve(cfg["_base"], training.get("cache", "cache"))
    world = nproc or WORLD_SIZE
    batch_size = int(training.get("batch_size", 1))
    grad_accum = int(training.get("grad_accum", 4))
    epochs = int(training.get("epochs", 50))
    val_split = float(training.get("val_split", 0.1))
    val_seed = int(training.get("val_seed", 1234))
    eval_every = int(training.get("eval_every", 200))
    eval_limit = training.get("eval_limit", None)
    seed = int(training.get("seed", 42))
    if eval_limit is not None:
        eval_limit = int(eval_limit)

    song_ids = sorted(p.stem for p in cache_dir.glob("*.pt"))
    if not song_ids:
        raise RuntimeError(f"cache 目录 {cache_dir} 为空")

    if 0.0 < val_split < 1.0:
        rng_split = random.Random(val_seed)
        val_ids = rng_split.sample(song_ids, max(1, int(len(song_ids) * val_split)))
        val_set = set(val_ids)
        train_ids = [sid for sid in song_ids if sid not in val_set]
    else:
        val_ids: List[str] = []
        train_ids = list(song_ids)

    seg_counts: Dict[str, int] = {}
    for mf in cache_dir.glob("_manifest_rank*.json"):
        seg_counts.update(json.loads(mf.read_text(encoding="utf-8")))

    rng_shard = random.Random(seed)
    shard_train = list(train_ids)
    rng_shard.shuffle(shard_train)
    rank_segs_all = [
        sum(seg_counts.get(sid, 0) for sid in shard_train[r::world])
        for r in range(world)
    ]
    target_segs = min(rank_segs_all)
    total_train_segs = sum(seg_counts.get(sid, 0) for sid in train_ids)

    batches_per_epoch = math.ceil(target_segs / max(1, batch_size))
    opt_steps_per_epoch = math.ceil(batches_per_epoch / max(1, grad_accum))
    total_opt_steps = opt_steps_per_epoch * epochs
    evals_per_epoch = opt_steps_per_epoch // eval_every
    val_limit = eval_limit if eval_limit is not None else len(val_ids)

    print("=" * 62)
    print("训练计划预检（--info，未加载模型）")
    print("=" * 62)
    print(f"卡数               : {world}")
    print(f"总歌曲数           : {len(song_ids)}")
    print(f"训练集             : {len(train_ids)} 首")
    print(f"验证集             : {len(val_ids)} 首")
    if eval_limit is not None and eval_limit < len(val_ids):
        print(f"  每次评估截断     : 最多 {eval_limit} 首（eval_limit）")
    print(f"训练段数总量       : {total_train_segs}")
    print(f"每 rank 段数       : {rank_segs_all}")
    print(f"每 epoch 截齐到    : {target_segs} 段/rank（全局最小）")
    print(f"每 epoch           : {batches_per_epoch} batch（batch_size={batch_size}）"
          f"→ {opt_steps_per_epoch} 次 optimizer step（grad_accum={grad_accum}）")
    print(f"总步数             : {total_opt_steps} 步 / {epochs} 个 epoch")
    print(f"验证频率           : 每 {eval_every} 步一次 → 每 epoch {evals_per_epoch} 次")
    print(f"每次验证量         : {val_limit} 首歌（完整验证集 {len(val_ids)} 首）")
    print("=" * 62)
    print("提示：验证耗时约与『每次验证的歌数』成正比。若完整验证集耗时过长，")
    print("     把 config 里 eval_limit 调小（如 30~50），评估开销可降到秒级。")


def train(cfg: Dict[str, Any]) -> None:
    from acestep.training_v2.model_loader import (
        load_decoder_for_training,
        load_text_encoder,
        load_silence_latent,
    )
    from acestep.training.configs import LoRAConfig
    from acestep.training.lora_injection import inject_lora_into_dit
    from acestep.training.lora_checkpoint import save_lora_weights
    from acestep.training.dataset_builder_modules.preprocess_text import encode_text
    from acestep.training.path_safety import set_safe_root

    training = cfg["training"]
    model_cfg = cfg["model"]
    checkpoint = model_cfg["checkpoint"]
    variant = model_cfg.get("variant", "turbo")
    precision = model_cfg.get("precision", "bf16")
    dtype = resolve_dtype(precision)
    device = f"cuda:{LOCAL_RANK}" if torch.cuda.is_available() else "cpu"

    cache_dir = _resolve(cfg["_base"], training.get("cache", "cache"))
    output_dir = _resolve(cfg["_base"], training.get("output", "output"))

    # path_safety 默认把保存路径限制在 CWD。output 目录现在是指向 NVMe 的符号链接，
    # 而 safe_path 会用 realpath 解析符号链接，所以 safe root 必须设为 output 目录的
    # realpath（NVMe 上的实际位置），否则经符号链接保存会被判为「逃逸 safe root」。
    set_safe_root(os.path.realpath(str(output_dir)))

    epochs = int(training.get("epochs", 50))
    lr = float(training.get("lr", 1e-4))
    batch_size = int(training.get("batch_size", 1))
    grad_accum = int(training.get("grad_accum", 4))
    max_grad_norm = float(training.get("max_grad_norm", 1.0))
    weight_decay = float(training.get("weight_decay", 0.01))
    warmup_steps = int(training.get("warmup_steps", 100))
    save_every = int(training.get("save_every", 10))
    save_every_steps = int(training.get("save_every_steps", 500))  # 每 N 个 optimizer step 存一次（防中断丢进度）
    seed = int(training.get("seed", 42))
    cfg_ratio = float(training.get("cfg_ratio", 0.15))
    prompt = cfg.get("prompt", "")

    # 训练/验证集划分 + 定期验证
    val_split = float(training.get("val_split", 0.1))
    val_seed = int(training.get("val_seed", 1234))
    eval_every = int(training.get("eval_every", 200))       # 每多少个 optimizer step 评估一次
    eval_limit = training.get("eval_limit", None)           # 每次评估最多验证多少首歌（rank0 本地评估）
    log_every = int(training.get("log_every", 50))          # 每多少个 optimizer step 写一次 train loss
    metrics_file = training.get("metrics_file", "metrics.csv")
    if eval_limit is not None:
        eval_limit = int(eval_limit)

    if not prompt:
        raise ValueError("config 中缺少全局 prompt（文本条件）")

    torch.manual_seed(seed)

    # 收集已缓存的歌曲，并按歌曲切分训练/验证集（验证集按 val_split 占比，随机种子固定）
    song_ids = sorted(p.stem for p in cache_dir.glob("*.pt"))
    if not song_ids:
        raise RuntimeError(f"cache 目录 {cache_dir} 为空，请先运行 --preprocess")
    if 0.0 < val_split < 1.0:
        rng_split = random.Random(val_seed)
        val_ids = rng_split.sample(song_ids, max(1, int(len(song_ids) * val_split)))
        val_set = set(val_ids)
        train_ids = [sid for sid in song_ids if sid not in val_set]
    else:
        val_ids: List[str] = []
        train_ids = list(song_ids)
    log(f"加载 {len(song_ids)} 首：训练 {len(train_ids)} / 验证 {len(val_ids)}")

    # 从预处理清单读每首歌的片段数（用于均衡分片 + 估算步数）
    seg_counts: Dict[str, int] = {}
    for mf in cache_dir.glob("_manifest_rank*.json"):
        seg_counts.update(json.loads(mf.read_text(encoding="utf-8")))

    # 均衡分片：训练集按歌曲打散后 round-robin 分给各 rank，再按「段数最少的 rank」截齐，
    # 保证各 rank 每个 epoch 的 backward() 次数一致（DDP 梯度 allreduce 要求各 rank 步数一致）。
    rng_shard = random.Random(seed)
    shard_train = list(train_ids)
    rng_shard.shuffle(shard_train)
    rank_train = shard_train[RANK::WORLD_SIZE]
    rank_segs_all = [
        sum(seg_counts.get(sid, 0) for sid in shard_train[r::WORLD_SIZE])
        for r in range(WORLD_SIZE)
    ]
    target_segs = min(rank_segs_all)
    if target_segs <= 0:
        raise RuntimeError(
            "预处理清单不完整（_manifest_rank*.json 缺少歌曲片段数），"
            "请重新运行 --preprocess 生成完整清单后再训练"
        )
    log(
        f"本 rank 训练歌 {len(rank_train)} 首 / 段数 {rank_segs_all[RANK]}，"
        f"按全局最小截齐到 {target_segs} 段/epoch"
    )

    # 加载模型并注入 LoRA
    log(f"加载 DiT（variant={variant}, device={device}）...")
    model = load_decoder_for_training(checkpoint, variant, device, precision)
    pool_window_size = int(getattr(model.config, "pool_window_size", 5))

    lora_cfg = LoRAConfig(
        r=int(cfg.get("lora", {}).get("r", 8)),
        alpha=int(cfg.get("lora", {}).get("alpha", 16)),
        dropout=float(cfg.get("lora", {}).get("dropout", 0.1)),
        target_modules=cfg.get("lora", {}).get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"]),
    )
    model, info = inject_lora_into_dit(model, lora_cfg)
    log(f"LoRA: {info['trainable_params']:,} 可训练 / {info['total_params']:,} 总参数 "
        f"({info['trainable_ratio'] * 100:.2f}%)")

    if WORLD_SIZE > 1:
        model = DDP(
            model,
            device_ids=[LOCAL_RANK],
            find_unused_parameters=True,
        )
        raw_model = model.module
    else:
        raw_model = model
    raw_model.decoder.train()  # 仅 decoder 进入 train 模式（LoRA dropout 生效）

    # 加载 silence_latent + 文本编码器
    silence_latent = load_silence_latent(checkpoint, device, precision, variant=variant)
    silence_latent = silence_latent.to(device=device, dtype=dtype)

    tokenizer, text_encoder = load_text_encoder(checkpoint, device, precision)
    with torch.no_grad():
        text_hs, text_mask = encode_text(text_encoder, tokenizer, prompt, device, dtype)
    text_hs = text_hs.to(device=device, dtype=dtype)
    text_mask = text_mask.to(device=device, dtype=dtype)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)

    autocast_ctx = (
        torch.autocast(device_type="cuda", dtype=dtype)
        if torch.cuda.is_available()
        else __import__("contextlib").nullcontext()
    )

    # 步数估算（用于 cosine 调度）：所有 rank 每 epoch 处理 target_segs 段
    batches_per_epoch = math.ceil(target_segs / max(1, batch_size))
    opt_steps_per_epoch = math.ceil(batches_per_epoch / max(1, grad_accum))
    total_opt_steps = opt_steps_per_epoch * epochs
    log(
        f"每 epoch {target_segs} 段（batch_size={batch_size} → {batches_per_epoch} 个 batch，"
        f"grad_accum={grad_accum} → {opt_steps_per_epoch} 次 optimizer step）"
    )

    # 指标 CSV（rank0 写）：列 step,train_loss,val_loss
    csv_path = output_dir / metrics_file
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_fh = None
    csv_writer = None
    if RANK == 0:
        csv_fh = open(str(csv_path), "w", newline="")
        csv_writer = csv.writer(csv_fh)
        csv_writer.writerow(["step", "train_loss", "val_loss"])
        csv_fh.flush()

    def run_eval() -> float:
        """在验证集上评估平均 loss（仅 rank0，本地前向，无 collective；其余 rank 在 barrier 等）。

        eval_limit 限制每次评估的验证歌数，控制开销。
        """
        raw_model.decoder.eval()
        t0 = time.time()
        total_loss = 0.0
        total_segs = 0
        val_songs = val_ids[:eval_limit] if eval_limit is not None else val_ids
        for sid in val_songs:
            data = torch.load(cache_dir / f"{sid}.pt", weights_only=True)
            structs_all = data["structs"]
            if not structs_all:
                continue
            struct = structs_all[0]  # 验证时固定用第 0 个结构变体
            buffer: List[Dict[str, Any]] = []
            for seg in data["segments"]:
                buffer.append(_slice_segment(data["target"], data["refer"], struct, seg, pool_window_size))
                if len(buffer) >= batch_size:
                    with torch.no_grad():
                        loss, B = _run_batch(
                            raw_model, buffer, text_hs, text_mask, tokenizer, text_encoder,
                            silence_latent, pool_window_size, device, dtype, 0.0, autocast_ctx,
                        )
                    buffer = []
                    if loss is not None:
                        total_loss += loss.item() * B
                        total_segs += B
            if buffer:
                with torch.no_grad():
                    loss, B = _run_batch(
                        raw_model, buffer, text_hs, text_mask, tokenizer, text_encoder,
                        silence_latent, pool_window_size, device, dtype, 0.0, autocast_ctx,
                    )
                if loss is not None:
                    total_loss += loss.item() * B
                    total_segs += B
        raw_model.decoder.train()
        dt = time.time() - t0
        log(f"验证 {len(val_songs)} 首歌 / {total_segs} 段，耗时 {dt:.1f}s")
        return total_loss / max(1, total_segs)

    # 训练开始前先评估一次，作为基线（各 rank 在 barrier 同步，避免 rank0 评估时其它 rank 前向/反向不同步）
    if RANK == 0:
        baseline = run_eval()
        csv_writer.writerow([0, "", f"{baseline:.6f}"])
        csv_fh.flush()
        log(f"初始验证 loss={baseline:.6f}")
    if WORLD_SIZE > 1:
        dist.barrier()

    opt_step = 0
    train_loss_sum = 0.0
    train_segs = 0
    log("开始训练")

    for epoch in range(epochs):
        epoch_loss = 0.0
        epoch_segs = 0
        buffer: List[Dict[str, Any]] = []

        # 每个 epoch 重新打乱本 rank 的歌单顺序（固定种子，可复现）
        epoch_songs = list(rank_train)
        random.Random(seed + epoch + 1).shuffle(epoch_songs)

        def flush() -> None:
            nonlocal opt_step, epoch_loss, epoch_segs, buffer, train_loss_sum, train_segs
            if not buffer:
                return
            items = buffer
            buffer = []
            loss, B = _run_batch(
                model, items, text_hs, text_mask, tokenizer, text_encoder,
                silence_latent, pool_window_size, device, dtype, cfg_ratio, autocast_ctx,
            )
            if loss is None:
                return
            epoch_segs += B
            epoch_loss += loss.item() * B
            train_loss_sum += loss.item() * B
            train_segs += B
            (loss / grad_accum).backward()
            opt_step += 1

            if opt_step % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                # cosine + warmup（按 optimizer step 数）
                n_opt = opt_step // grad_accum
                if n_opt <= warmup_steps:
                    ratio = n_opt / max(1, warmup_steps)
                else:
                    prog = (n_opt - warmup_steps) / max(1, total_opt_steps - warmup_steps)
                    ratio = 0.5 * (1 + math.cos(math.pi * min(prog, 1.0)))
                for pg in optimizer.param_groups:
                    pg["lr"] = lr * ratio

                # 定期验证（rank0 本地评估 + barrier 同步，保证各 rank 步调一致）
                if n_opt % eval_every == 0:
                    val_loss = None
                    if RANK == 0:
                        val_loss = run_eval()
                    if WORLD_SIZE > 1:
                        dist.barrier()
                    if RANK == 0:
                        avg = train_loss_sum / max(1, train_segs)
                        csv_writer.writerow([n_opt, f"{avg:.6f}", f"{val_loss:.6f}"])
                        csv_fh.flush()
                        train_loss_sum = 0.0
                        train_segs = 0
                        log(f"epoch {epoch + 1}/{epochs} step {n_opt} train_loss={avg:.6f} val_loss={val_loss:.6f}")
                elif n_opt % log_every == 0 and RANK == 0:
                    avg = train_loss_sum / max(1, train_segs)
                    csv_writer.writerow([n_opt, f"{avg:.6f}", ""])
                    csv_fh.flush()
                    train_loss_sum = 0.0
                    train_segs = 0
                    log(f"epoch {epoch + 1}/{epochs} step {n_opt} train_loss={avg:.6f}")

                # 按 step 保存 checkpoint（防中断丢进度；rank0 本地写，不涉及 collective）
                if n_opt % save_every_steps == 0 and RANK == 0:
                    save_lora_weights(raw_model, str(output_dir / f"step_{n_opt}"))
                    log(f"已保存 step 检查点到 {output_dir / f'step_{n_opt}'}")

        segs_added = 0
        for sid in epoch_songs:
            if segs_added >= target_segs:
                break
            data = torch.load(cache_dir / f"{sid}.pt", weights_only=True)
            target_all = data["target"]   # [Tt, 64] (cpu)
            refer_all = data["refer"]     # [Tr, 64]
            structs_all = data["structs"]  # list[T, 64]
            segments = data["segments"]    # list[dict]

            n_struct = len(structs_all)
            if n_struct == 0:
                continue
            struct = structs_all[epoch % n_struct]  # round-robin

            for seg in segments:
                if segs_added >= target_segs:
                    break
                buffer.append(_slice_segment(target_all, refer_all, struct, seg, pool_window_size))
                segs_added += 1
                if len(buffer) >= batch_size:
                    flush()

        flush()  # 尾批（各 rank 的 target_segs 相同 → flush 次数一致，DDP 才能同步）

        if epoch_segs > 0 and RANK == 0:
            log(f"epoch {epoch + 1}/{epochs} avg_loss={epoch_loss / epoch_segs:.6f}")

        if (epoch + 1) % save_every == 0 and RANK == 0:
            save_lora_weights(raw_model, str(output_dir / f"epoch_{epoch + 1}"))
            log(f"已保存 adapter 到 {output_dir / f'epoch_{epoch + 1}'}")

    if RANK == 0:
        save_lora_weights(raw_model, str(output_dir))
        log(f"最终 adapter 已保存到 {output_dir}")
        if csv_fh is not None:
            csv_fh.close()

    _cleanup_distributed()


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ACE-Step 单机多卡 LoRA 微调（结构+音色+目标+歌词）")
    p.add_argument("--config", required=True, help="YAML 配置文件路径")
    p.add_argument("--preprocess", action="store_true", help="只跑预处理（VAE 编码 + 歌词切片缓存）")
    p.add_argument("--info", action="store_true", help="只打印训练/验证集划分和步数计划，不加载模型")
    p.add_argument("--nproc", type=int, default=None, help="预检时按 N 卡计算（默认取环境 WORLD_SIZE）")
    return p.parse_args()


def main() -> int:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    args = parse_args()
    cfg = load_config(args.config)

    if args.info:
        info(cfg, args.nproc)  # 纯预检，不需要分布式初始化 / 模型
        return 0

    _setup_distributed()

    if args.preprocess:
        preprocess(cfg)
    else:
        train(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
