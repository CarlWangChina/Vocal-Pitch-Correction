#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
跑调 + 加噪 模拟脚本

在 audio_outtune（已跑调、节奏不变）的基础上，随机叠加一条 DNS-Noise 真实噪声，
信噪比在 [snr_min, snr_max] dB 内均匀随机，输出仍为 m4a（aac 192k / 44.1 kHz / 立体声）。

设计要点
  1. 噪声源 = data/DNS-Noise/noise/*.parquet（48 个文件 / 63810 条 24 kHz 单声道 FLAC）。
     逐条按 parquet 元数据里记的 num_rows 做**按行均匀**随机抽取，不读全表。
  2. 噪声是 24 kHz（带限 12 kHz），音频是 44.1 kHz → 交给 ffmpeg 重采样（-ar 44100），
     不用 scipy，避免额外依赖；噪声长度不足则循环铺满并随机起相位。
  3. 左右声道使用**同一条**噪声（环境噪声语义，相关性高）。
  4. 全流程 ffmpeg 管道（raw f32le），不落中间 wav；每个输出文件独立随机种子，可复现。
  5. 逐文件记录实现 SNR / 抽到的噪声来源，落成 snr_manifest.csv，方便训练侧筛选。

用法示例
  python audio_make_outtune_noise.py --sample 20 --seed 0 \
      --out-dir /tmp/outtune_noise_pilot          # 抽 20 首做验听
  python audio_make_outtune_noise.py --limit 3    # 只处理前 3 个（冒烟）
  python audio_make_outtune_noise.py --workers 16 # 全量并行

依赖：pyarrow + numpy + soundfile（都不需要 GPU），ffmpeg 在 PATH 里。
推荐环境：/home/w-4090/miniconda3/envs/acestep/bin/python（该 env 已装 pyarrow）
"""

import argparse
import glob
import logging
import os
import random
import shutil
import subprocess
import traceback
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

log = logging.getLogger("audio_make_outtune_noise")

AUDIO_EXTS = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac", ".wma"}
TARGET_SR = 44100
AAC_BITRATE = "192k"

# 每个 worker 进程内部缓存已读入内存的 (parquet, row_group) → bytes 列表。
# 任务按 parquet 排序下发，故缓存 1~2 个 row group 即可避免重复读盘。
_CACHE_MAX = 2
_NOISE_CACHE = OrderedDict()

# 抽到纯静音噪声条目时的重抽上限(见 process_one 注释)
_MAX_NOISE_RETRY = 5


# --------------------------------------------------------------------------- #
# 外部工具
# --------------------------------------------------------------------------- #
def resolve_ffmpeg(ffmpeg_arg):
    if ffmpeg_arg and shutil.which(ffmpeg_arg):
        return ffmpeg_arg
    if shutil.which("ffmpeg"):
        return "ffmpeg"
    raise RuntimeError("未找到 ffmpeg，请安装或用 --ffmpeg 指定路径")


def _run(cmd, stdin_bytes=None):
    p = subprocess.run(
        cmd, input=stdin_bytes, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    if p.returncode != 0:
        tail = p.stderr.decode("utf-8", "replace").strip().splitlines()[-6:]
        raise RuntimeError(f"{cmd[0]} 失败 (exit {p.returncode}): " + " | ".join(tail))
    return p


def decode_audio(ffmpeg, src):
    """任意音频 → (N, 2) float32 @ TARGET_SR（ffmpeg 管道，不落盘）。"""
    p = _run([ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(src),
              "-vn", "-f", "f32le", "-acodec", "pcm_f32le",
              "-ar", str(TARGET_SR), "-ac", "2", "-"])
    return np.frombuffer(p.stdout, dtype="<f4").reshape(-1, 2)


def decode_noise(ffmpeg, raw_bytes):
    """FLAC 字节 → (M,) float32 单声道 @ TARGET_SR。"""
    p = _run([ffmpeg, "-hide_banner", "-loglevel", "error", "-i", "pipe:0",
              "-vn", "-f", "f32le", "-acodec", "pcm_f32le",
              "-ar", str(TARGET_SR), "-ac", "1", "-"], stdin_bytes=raw_bytes)
    return np.frombuffer(p.stdout, dtype="<f4")


def encode_m4a(ffmpeg, data, out_path):
    """(N, 2) float32 → m4a（aac）。"""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(out_path) + ".part"
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
           "-f", "f32le", "-ar", str(TARGET_SR), "-ac", "2", "-i", "pipe:0",
           "-vn", "-c:a", "aac", "-b:a", AAC_BITRATE, "-f", "mp4", tmp]
    _run(cmd, stdin_bytes=np.ascontiguousarray(data, dtype="<f4").tobytes())
    os.replace(tmp, out_path)


# --------------------------------------------------------------------------- #
# 噪声索引与抽取
# --------------------------------------------------------------------------- #
def build_noise_index(noise_dir):
    """扫 parquet 元数据，返回 [(path, row_group, n_rows), ...] 扁平列表（不读数据）。"""
    index = []
    for f in sorted(glob.glob(os.path.join(str(noise_dir), "*.parquet"))):
        pf = pq.ParquetFile(f)
        md = pf.metadata
        for rg in range(md.num_row_groups):
            n = md.row_group(rg).num_rows
            if n > 0:
                index.append((f, rg, n))
    if not index:
        raise RuntimeError(f"{noise_dir} 下没有可用的 noise parquet")
    return index


def pick_noise_row(rng, index, cum, total):
    """按行均匀随机抽一条噪声，返回 (path, row_group, row_in_group)。"""
    k = rng.randrange(total)
    lo, hi = 0, len(cum) - 1
    while lo < hi:                       # 二分找到 k 落在哪个 row group
        mid = (lo + hi) // 2
        if cum[mid] <= k:
            lo = mid + 1
        else:
            hi = mid
    path, rg, _ = index[lo]
    return path, rg, k - (cum[lo - 1] if lo > 0 else 0)


def get_row_group(path, rg, cache):
    key = (path, rg)
    if key in cache:
        cache.move_to_end(key)
        return cache[key]
    tbl = pq.ParquetFile(path).read_row_group(rg, columns=["audio"])
    blobs = [d["bytes"] for d in tbl["audio"].to_pylist()]
    cache[key] = blobs
    while len(cache) > _CACHE_MAX:
        cache.popitem(last=False)
    return blobs


# --------------------------------------------------------------------------- #
# 混音
# --------------------------------------------------------------------------- #
def mix_at_snr(sig, noise, snr_db):
    """把 noise 铺到 sig 的长度并按目标 SNR 混合，返回 (mixed, gain, rms_sig, rms_noise)。"""
    n = sig.shape[0]
    if noise.size == 0:
        raise RuntimeError("噪声解码为空")
    if noise.size < n:
        reps = int(np.ceil(n / noise.size))
        noise = np.tile(noise, reps)
    noise = noise[:n]

    rms_sig = float(np.sqrt((sig.astype(np.float64) ** 2).mean()))
    rms_noise = float(np.sqrt((noise.astype(np.float64) ** 2).mean()))
    if rms_noise <= 0:
        raise RuntimeError("噪声能量为 0")

    target_noise_rms = rms_sig / (10.0 ** (snr_db / 20.0))
    gain = target_noise_rms / rms_noise

    mixed = sig + (gain * noise)[:, None]
    peak = float(np.abs(mixed).max())
    scale = 1.0
    if peak > 0.999:                     # 等比衰减，SNR 不受影响
        scale = 0.999 / peak
        mixed = mixed * scale
    return (mixed.astype(np.float32), gain * scale, rms_sig, rms_noise)


# --------------------------------------------------------------------------- #
# 单文件处理
# --------------------------------------------------------------------------- #
def process_one(src, out_path, seed, cfg, index, cum, total, ffmpeg):
    rng = random.Random(seed)

    sig = decode_audio(ffmpeg, src)
    if sig.shape[0] == 0:
        raise RuntimeError("源音频解码为空")

    # DNS-Noise 里有极少数条目是纯静音(全零)。rms=0 时按 SNR 混合无解(要无穷增益),
    # 旧实现直接抛错, 全量跑下来 13 首歌(且都在训练 id 列表里)就这么失败了。
    # 改为重抽: rng 是逐文件固定种子的, 重抽次数确定 -> 结果仍可复现。
    noise = None
    for _ in range(_MAX_NOISE_RETRY):
        npath, rg, row = pick_noise_row(rng, index, cum, total)
        blobs = get_row_group(npath, rg, _NOISE_CACHE)
        cand = decode_noise(ffmpeg, blobs[row])
        if cand.size and float(np.sqrt((cand.astype(np.float64) ** 2).mean())) > 0:
            noise = cand
            break
    if noise is None:
        raise RuntimeError(f"连续 {_MAX_NOISE_RETRY} 次抽到的噪声能量均为 0")

    snr_db = rng.uniform(cfg["snr_min"], cfg["snr_max"])
    mixed, gain, rms_sig, rms_noise = mix_at_snr(sig, noise, snr_db)
    encode_m4a(ffmpeg, mixed, out_path)

    return {
        "id": Path(src).stem,
        "snr_db_target": round(snr_db, 3),
        "noise_parquet": os.path.basename(npath),
        "noise_row_group": rg,
        "noise_row": row,
        "gain": round(gain, 8),
        "rms_sig": round(rms_sig, 6),
        "rms_noise": round(rms_noise, 6),
        "samples": int(sig.shape[0]),
    }


def _worker(task):
    (src, out_path, seed, cfg, index, cum, total, ffmpeg) = task
    try:
        return (Path(src).stem, process_one(src, out_path, seed, cfg,
                                            index, cum, total, ffmpeg), None)
    except Exception:
        return (Path(src).stem, None, traceback.format_exc())


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="跑调基础上随机叠加 DNS-Noise 噪声 (输出 m4a)")
    ap.add_argument("--in-dir", default=str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/data/audio_outtune",
                    help="输入目录（已跑调音频）")
    ap.add_argument("--out-dir", default=str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/data/audio_outtune_noise",
                    help="输出目录，生成 {音频id}.m4a")
    ap.add_argument("--noise-dir", default=str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/data/DNS-Noise/noise",
                    help="DNS-Noise 的 noise split 目录（parquet）")
    ap.add_argument("--snr-min", type=float, default=5.0, help="SNR 下界 dB")
    ap.add_argument("--snr-max", type=float, default=25.0, help="SNR 上界 dB")
    ap.add_argument("--seed", type=int, default=0, help="随机种子基（每文件 + 序号，可复现）")
    ap.add_argument("--workers", type=int, default=16, help="并行进程数")
    ap.add_argument("--limit", type=int, default=None, help="只处理前 N 个（测试用）")
    ap.add_argument("--sample", type=int, default=None, help="从输入目录随机抽 N 个（验听用）")
    ap.add_argument("--shard", type=int, default=0, help="切片编号（0 起）")
    ap.add_argument("--num-shards", type=int, default=1, help="总切片数")
    ap.add_argument("--skip-existing", action="store_true", default=True, help="跳过已存在输出（断点续跑）")
    ap.add_argument("--no-skip-existing", dest="skip_existing", action="store_false")
    ap.add_argument("--manifest", default=None, help="CSV 清单路径，默认 <out-dir>/snr_manifest.csv")
    ap.add_argument("--dry-run", action="store_true", help="只列任务与抽样结果，不处理")
    ap.add_argument("--ffmpeg", default="ffmpeg")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")

    ffmpeg = resolve_ffmpeg(args.ffmpeg)
    in_dir, out_dir = Path(args.in_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = Path(args.manifest) if args.manifest else out_dir / "snr_manifest.csv"

    index = build_noise_index(args.noise_dir)
    cum = np.cumsum([n for _, _, n in index]).tolist()
    total = int(cum[-1])
    log.info("ffmpeg=%s  workers=%d", ffmpeg, args.workers)
    log.info("噪声索引: %d 个 row group / %d 个文件, 共 %d 条可选噪声",
             len(index), len({p for p, _, _ in index}), total)

    files = sorted(p for p in in_dir.iterdir()
                   if p.is_file() and p.suffix.lower() in AUDIO_EXTS)
    if not files:
        raise RuntimeError(f"{in_dir} 下没有音频")

    if args.sample:                        # 随机抽 N（验听用，跨全集分散取）
        files = sorted(random.Random(args.seed).sample(files, min(args.sample, len(files))))
    if args.num_shards > 1:
        if not (0 <= args.shard < args.num_shards):
            raise RuntimeError(f"--shard 必须在 [0, {args.num_shards}) 内")
        files = files[args.shard::args.num_shards]

    cfg = {"snr_min": args.snr_min, "snr_max": args.snr_max}
    tasks, skipped = [], 0
    for idx, src in enumerate(files):
        if args.limit and len(tasks) >= args.limit:
            break
        out_path = out_dir / f"{src.stem}.m4a"
        if args.skip_existing and out_path.exists():
            skipped += 1
            continue
        tasks.append((str(src), str(out_path), args.seed + idx, cfg,
                      index, cum, total, ffmpeg))

    # 按噪声 parquet 排序下发：同一 worker 连续处理同文件的样本，row group 只读一次
    tasks.sort(key=lambda t: (t[4][0][0], t[4][0][1]))
    log.info("待处理: %d, 跳过: %d, 输出: %s", len(tasks), skipped, out_dir)
    if args.dry_run:
        for t in tasks[:10]:
            print("  DRY:", t[0], "->", t[1])
        return
    if not tasks:
        return

    results, failed = [], 0
    if args.workers <= 1:
        for t in tasks:
            name, res, err = _worker(t)
            if err is None:
                results.append(res)
                log.info("[%d/%d] %s snr=%.1f", len(results) + failed, len(tasks),
                         name, res["snr_db_target"])
            else:
                failed += 1
                log.warning("[%d/%d] %s 失败:\n%s", len(results) + failed, len(tasks), name, err)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_worker, t) for t in tasks]
            for fut in as_completed(futs):
                name, res, err = fut.result()
                if err is None:
                    results.append(res)
                    if len(results) % 200 == 0:
                        log.info("进度 %d/%d", len(results) + failed, len(tasks))
                else:
                    failed += 1
                    log.warning("[%d/%d] %s 失败:\n%s",
                                len(results) + failed, len(tasks), name, err)

    if results:
        write_header = not manifest.exists()
        with open(manifest, "a", encoding="utf-8") as f:
            if write_header:
                f.write("id,snr_db_target,noise_parquet,noise_row_group,noise_row,"
                        "gain,rms_sig,rms_noise,samples\n")
            for r in sorted(results, key=lambda r: r["id"]):
                f.write(",".join(str(r[k]) for k in
                                 ("id", "snr_db_target", "noise_parquet", "noise_row_group",
                                  "noise_row", "gain", "rms_sig", "rms_noise", "samples")) + "\n")
        snrs = np.array([r["snr_db_target"] for r in results])
        log.info("SNR 实测分布: min=%.1f 中位=%.1f max=%.1f dB",
                 snrs.min(), np.median(snrs), snrs.max())
        log.info("清单: %s", manifest)

    log.info("完成: 生成 %d, 跳过 %d, 失败 %d", len(results), skipped, failed)


if __name__ == "__main__":
    main()
