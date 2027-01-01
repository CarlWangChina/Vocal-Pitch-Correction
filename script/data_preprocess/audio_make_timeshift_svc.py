#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""timeshift_svc: 在 timeshift 的基础上, 用 samoye 把音色随机换成"另一个人"。

与 audio_make_outtune_svc.py(产出 audio_outtune_svc)同构, 差别只在内容源:
  - 内容源 = data/audio_timeshift(时间偏移那一路), 音高/节奏沿用 timeshift, 只换音色。
  - 用途: phase 4 训练的 ts 槽(ts_route=timeshift_svc) —— ts 槽音色被换成别人后,
    模型只能从 ot 槽(outtune)取音色, 把"输出音色跟错参考"用数据构造解决。

音色参考: timeshift_svc_spk_map.tsv(被测 id -> spk16k 片段, 片段来自 audio_ori_old 的
"中间 30 秒有声片段")。特征/推理/落盘复用 audio_convert.py 已验证过的函数。

用法:
  python audio_make_timeshift_svc.py --limit 3 --gpu 0        # 测试
  CUDA_VISIBLE_DEVICES=$i python ... --gpu 0 --shard $i --num-shards 8
"""

import argparse
import logging
import os
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import torch

# 复用 audio_convert.py 的模型加载 / 特征提取 / svc 推理 / ffmpeg 落盘
sys.path.insert(0, str(Path(__file__).resolve().parent))
import audio_convert as ac  # noqa: E402

log = logging.getLogger("audio_make_timeshift_svc")


def load_spk_map(path):
    """读 make_spk_map_old.py 写的 被测id -> 参考音色stem 映射。"""
    m = {}
    for ln in open(path, encoding="utf-8"):
        if ln.startswith("#") or not ln.strip():
            continue
        parts = ln.rstrip("\n").split("\t")
        if len(parts) >= 2:
            m[parts[0]] = parts[1]
    return m


def main():
    ap = argparse.ArgumentParser(description="timeshift + 换音色 (samoye SVC)")
    ap.add_argument("--src-dir", default="/mnt/nvme0n1p1/audio_edit/data/audio_timeshift")
    ap.add_argument("--spk-dir", default="/mnt/nvme0n1p1/audio_edit/data/spk16k")
    ap.add_argument("--spk-map", default="/mnt/nvme0n1p1/audio_edit/data/timeshift_svc_spk_map.tsv")
    ap.add_argument("--out-dir", default="/mnt/nvme0n1p1/audio_edit/data/audio_timeshift_svc")
    ap.add_argument("--id-list", default=None,
                    help="只处理这个文件里的 id(默认处理 src-dir 下全部)。audio_timeshift 里"
                         "混着多条轨道的产物时必须给, 否则会多跑一倍")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--skip-existing", action="store_true", default=True)
    ap.add_argument("--no-skip-existing", dest="skip_existing", action="store_false")
    ap.add_argument("--config", type=str,
                    default=os.path.join(ac.SAMOYE_DIR, "configs", "sovits_spk_1700h.yaml"))
    ap.add_argument("--model", type=str,
                    default=os.path.join(ac.SAMOYE_DIR, "vits_pretrain", "sovits_spk_1700h_0020.pt"))
    ap.add_argument("--whisper-ckpt", type=str,
                    default=os.path.join(ac.SAMOYE_DIR, "whisper_pretrain", "large-v2.pt"))
    ap.add_argument("--hubert-ckpt", type=str,
                    default=os.path.join(ac.SAMOYE_DIR, "hubert_pretrain", "hubert-soft-0d54a1f4.pt"))
    ap.add_argument("--spk-encoder", type=str, default="inner")
    ap.add_argument("--ffmpeg", type=str, default="ffmpeg")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")

    if not torch.cuda.is_available():
        raise RuntimeError("未检测到可用 GPU, samoye 推理需要 CUDA")
    ac.DEVICE = torch.device(f"cuda:{args.gpu}")
    log.info("设备 %s (shard %d/%d)", ac.DEVICE, args.shard, args.num_shards)

    ffmpeg = ac.resolve_ffmpeg(args.ffmpeg)
    spk_map = load_spk_map(args.spk_map)
    log.info("音色映射 %d 条", len(spk_map))

    src_dir, spk_dir, out_dir = Path(args.src_dir), Path(args.spk_dir), Path(args.out_dir)
    all_files = ac.list_audio_files(src_dir)
    if not all_files:
        raise RuntimeError(f"{src_dir} 下没有音频")
    if args.id_list and Path(args.id_list).is_file():
        want = {ln.strip() for ln in open(args.id_list, encoding="utf-8") if ln.strip()}
        all_files = [f for f in all_files if f.stem in want]
        log.info("按 id-list 过滤: %d 个", len(all_files))
    if args.num_shards > 1:
        if not (0 <= args.shard < args.num_shards):
            raise RuntimeError(f"--shard {args.shard} 必须在 [0, {args.num_shards})")
        all_files = all_files[args.shard::args.num_shards]
    log.info("内容源 %d 个 (shard %d/%d)", len(all_files), args.shard, args.num_shards)

    models = ac.load_models(args)
    tmp_dir = tempfile.mkdtemp(prefix="timeshift_svc_")

    done = skipped = failed = 0
    total = len(all_files)
    try:
        for i, src in enumerate(all_files, 1):
            if args.limit and done + skipped >= args.limit:
                break
            sid = src.stem
            out_path = out_dir / f"{sid}.m4a"
            if args.skip_existing and out_path.exists():
                skipped += 1
                continue
            spk_stem = spk_map.get(sid)
            if not spk_stem:
                log.warning("%s 没有音色映射, 跳过", sid)
                skipped += 1
                continue
            ref = spk_dir / f"{spk_stem}.wav"
            if not ref.exists():
                log.warning("%s 的音色片段不存在: %s, 跳过", sid, ref)
                skipped += 1
                continue
            try:
                import time as _t
                _t0 = _t.time()
                ppg_raw = ac.extract_ppg(models["whisper"], str(src))
                _t1 = _t.time()
                vec_raw = ac.extract_vec(models["hubert"], str(src))
                _t2 = _t.time()
                f0 = ac.extract_pitch(str(src))
                _t3 = _t.time()
                if ppg_raw.shape[0] == 0 or vec_raw.shape[0] == 0 or f0.shape[0] == 0:
                    log.warning("%s 特征为空, 跳过", sid)
                    skipped += 1
                    continue
                ppg = torch.FloatTensor(np.repeat(ppg_raw, 2, 0))
                vec = torch.FloatTensor(np.repeat(vec_raw, 2, 0))
                pit = torch.FloatTensor(f0)
                ac.synthesize_to_m4a(models, pit, ppg, vec, str(ref), out_path, tmp_dir, ffmpeg)
                _t4 = _t.time()
                done += 1
                log.info("[%d/%d] %s <- 音色 %s 完成 | ppg=%.2f vec=%.2f f0=%.2f svc=%.2f 总=%.2f",
                         i, total, sid, spk_stem, _t1 - _t0, _t2 - _t1, _t3 - _t2, _t4 - _t3,
                         _t4 - _t0)
            except Exception:
                failed += 1
                log.warning("[%d/%d] %s 失败:\n%s", i, total, sid, traceback.format_exc()[-800:])
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    log.info("完成: 生成 %d, 跳过 %d, 失败 %d (shard %d/%d)", done, skipped, failed,
             args.shard, args.num_shards)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
