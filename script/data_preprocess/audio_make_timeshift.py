#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""时间错位数据集生成 (rubberband --timemap)。

对应 todolist 第 1 步: 用 rubberband 的拉伸功能, 制造"跟着原音频唱、但时间没对齐"的数据。

思路(todolist 原文):
    每相邻两个区间为一组, 随机左右移动中间的连接点 0~30%, 制造没对齐的音频。
    (第一段长 la, 第二段长 lb, 连接点向右移动 d=(la+lb)*k, -0.3<k<0.3,
     移动后第一段长 la+d, 第二段长 lb-d)

实现方式:
    rubberband 2.0 的 `--timemap` 接收一张"源帧->目标帧"的映射表, 段间是**线性**拉伸,
    一次连续处理、无物理拼接点(和 audio_make_outtune.py 的 --pitchmap 同款, 不会爆音)。

    我把整首歌切成若干段, 相邻两段一组, 把每组的中间边界(连接点)按上述 d 平移, 组的两端
    边界不动。这样组内第一段被拉长/压短、第二段反向补偿, **总时长不变**(所以全局音高不变),
    连接点位置则偏移 d。写成 timemap 交给 rubberband 连续处理。

    另外, 在这层"局部连接点错位"之上, 还会把整首音频整体前后平移随机 ±max_global_shift 秒
    (提前补静音、末尾对应截断; 延迟则反之, 总时长不变), 模拟"整首歌整体没对齐"。

关于音高: rubberband CLI 的单次时间拉伸都会连音高一起变(实测 -T 0.5 把 440Hz 变成 220Hz)。
    但本 warp 净拉伸为 0, 全局音高不变, 只有段内 ±0.3 的速率带来的局部音高微漂移
    (最多约 ±0.4 半音), 对"没对齐"这个目标不构成问题; f0 的差异本来就由 outtune 负责。

并行:
  - `--workers N` 多进程并行(rubberband CPU 密集)。
  - `--shard/--num-shards` 切分。
  - 每首歌的随机由 `sha1(id)[:8]` 作为种子, 与 workers/shard 顺序无关, 可复现。
  - `--id-list` 只处理给定 id(默认直接用 data/cache/ids.txt 里那批)。

用法:
  python audio_make_timeshift.py --limit 3            # 只处理前 3 个, 测试
  python audio_make_timeshift.py --workers 16         # 全量
"""

import argparse
import hashlib
import logging
import os
import random
import shutil
import subprocess
import tempfile
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import soundfile as sf

log = logging.getLogger("audio_make_timeshift")

AUDIO_EXTS = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac", ".wma"}


# --------------------------------------------------------------------------- #
# 分段与 timemap 生成
# --------------------------------------------------------------------------- #
def gen_segment_bounds(n_samples, sr, min_seg_s, rng):
    """把整首歌随机切成若干段, 返回段边界(采样帧, 含 0 和 n_samples)。

    段长 >= min_seg_s, 随机分布, 用来模拟"一个音符一段"。
    """
    bounds = [0]
    pos = 0
    min_seg = int(min_seg_s * sr)
    while True:
        # 段长在 [min_seg, 4*min_seg) 均匀分布, 末尾直接封到 n_samples
        seg = int(rng.uniform(min_seg, 4 * min_seg))
        pos += seg
        if pos >= n_samples - min_seg:
            bounds.append(n_samples)
            break
        bounds.append(pos)
    return bounds


def gen_timemap(bounds, n_samples, sr, max_shift, rng):
    """根据段边界和随机连接点偏移生成 timemap 内容。

    返回 (文本, 段数)。相邻两段一组, 组内中间边界(连接点)平移 d=(la+lb)*k,
    -max_shift<k<max_shift; 组两端边界不动 -> 总时长不变。

    写成源帧->目标帧对: 源帧是原边界, 目标帧=原边界+累计平移(偶数边界平移为 0)。
    段间 rubberband 线性插值, 就得到"组内第一段拉长、第二段等量压短"的效果。
    """
    lines = []
    n_seg = len(bounds) - 1
    # 目标边界: 偶数(=组首)不动, 奇数(=组内连接点)平移 d
    target = list(bounds)
    for j in range(1, n_seg):  # 边界 1..n_seg-1 是内部连接点
        if j % 2 == 0:
            continue  # 组首, 不动
        la = bounds[j] - bounds[j - 1]
        lb = bounds[j + 1] - bounds[j]
        k = rng.uniform(-max_shift, max_shift)
        d = int(round((la + lb) * k))
        # 安全夹住: 平移后的目标必须严格夹在左右两个不动的边界之间(保持单调)
        lo = target[j - 1] + int(0.05 * la)
        hi = target[j + 1] - int(0.05 * lb)
        target[j] = min(max(bounds[j] + d, lo), hi)

    lines.append(f"0 0\n")
    for j in range(1, n_seg):
        lines.append(f"{bounds[j]} {target[j]}\n")
    lines.append(f"{n_samples} {n_samples}\n")
    return "".join(lines), n_seg


def id_seed(stem, global_seed):
    """用文件名的 sha1 前 8 字节做随机种子, 保证可复现且与并行顺序无关。"""
    h = hashlib.sha1(stem.encode("utf-8")).digest()[:8]
    return int.from_bytes(h, "big") ^ (global_seed or 0)


# --------------------------------------------------------------------------- #
# 外部工具
# --------------------------------------------------------------------------- #
def resolve_ffmpeg(ffmpeg_arg):
    if ffmpeg_arg and shutil.which(ffmpeg_arg):
        return ffmpeg_arg
    if shutil.which("ffmpeg"):
        return "ffmpeg"
    raise RuntimeError("未找到 ffmpeg")


def resolve_rubberband(rb_arg):
    for c in ([rb_arg] if rb_arg else []) + [shutil.which("rubberband") or "", "/usr/bin/rubberband"]:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    raise RuntimeError("未找到 rubberband 命令行工具(需支持 --timemap, 2.0 起)")


def decode_to_wav(src, dst_wav, ffmpeg):
    cmd = [ffmpeg, "-y", "-i", str(src), "-vn", "-acodec", "pcm_s16le", str(dst_wav)]
    subprocess.run(cmd, check=True, capture_output=True, text=True,
                   encoding="utf-8", errors="replace")


def encode_to_m4a(src_wav, dst_m4a, ffmpeg):
    cmd = [ffmpeg, "-y", "-i", str(src_wav), "-vn", "-c:a", "aac", "-b:a", "192k", str(dst_m4a)]
    subprocess.run(cmd, check=True, capture_output=True, text=True,
                   encoding="utf-8", errors="replace")


def run_rubberband_timemap(in_wav, out_wav, map_path, duration_s, rubberband):
    cmd = [rubberband, "--quiet", "--timemap", str(map_path),
           "--duration", f"{duration_s:.6f}", str(in_wav), str(out_wav)]
    subprocess.run(cmd, check=True, capture_output=True, text=True,
                   encoding="utf-8", errors="replace")


# --------------------------------------------------------------------------- #
# 单文件处理
# --------------------------------------------------------------------------- #
def process_one(src, out_path, rng, cfg, ffmpeg, rubberband):
    tmp_dir = tempfile.mkdtemp(prefix="timeshift_")
    try:
        in_wav = os.path.join(tmp_dir, "in.wav")
        decode_to_wav(src, in_wav, ffmpeg)
        sr = sf.info(in_wav).samplerate
        x, _ = sf.read(in_wav, dtype="float32", always_2d=False)
        if x.ndim > 1:
            x = x.mean(axis=1)  # 转单声道, 与预处理一致

        # 前后补静音: 这批数据里存在有声片段紧贴开头/结尾的情况。下面"整首整体平移"用的是
        # 截断式移位(shift<0 时直接切掉开头 shift 个采样、末尾补零), 边界上的真实音频会丢。
        # 先补 pad 秒静音再平移, 被吃掉的就是静音, 真实内容一点不丢。
        # 注意: 补的静音**保留在输出里**(输出比源长 2*pad 秒), 不在这里裁回去 —— 裁回去等于
        # 又把边界内容切掉了, pad 就白补了。下游 dataset.py 取 T=min(三路帧数) 且 ts 槽本就
        # 是"故意没对齐"的那一路, 长度多 4 秒无影响。
        pad = int(round(cfg.get("pad_sec", 0.0) * sr))
        if pad > 0:
            x = np.concatenate([np.zeros(pad, dtype=x.dtype), x, np.zeros(pad, dtype=x.dtype)])
        n = x.shape[0]

        # 整首音频整体前后平移随机 ±max_global_shift 秒: 提前补静音、末尾对应截断
        # (延迟则反之), 总时长不变。这是"整体没对齐", 叠加在下面局部连接点错位之上。
        # 平移后写回 wav, 后面 rubberband 读的就是平移后的音频。
        wrote = False
        gs = cfg.get("max_global_shift", 0.0)
        if gs > 0:
            shift = int(round(rng.uniform(-gs, gs) * sr))
            shift = max(min(shift, n - 1), -(n - 1))
            if shift > 0:
                x = np.concatenate([np.zeros(shift, dtype=x.dtype), x[:-shift]])
            elif shift < 0:
                x = np.concatenate([x[-shift:], np.zeros(-shift, dtype=x.dtype)])
            if shift != 0:
                in_wav = os.path.join(tmp_dir, "in_shift.wav")
                sf.write(in_wav, x, sr)
                wrote = True
        if pad > 0 and not wrote:
            # 只补了静音、没做平移: 也要落盘, 否则 rubberband 读的还是没 pad 的原文件
            in_wav = os.path.join(tmp_dir, "in_pad.wav")
            sf.write(in_wav, x, sr)

        bounds = gen_segment_bounds(n, sr, cfg["min_seg_s"], rng)
        if len(bounds) < 3:
            # 音频太短(< 2 段), 没有可移动的连接点, 直接原样转码
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            encode_to_m4a(in_wav, out_path, ffmpeg)
            return None

        timemap, n_seg = gen_timemap(bounds, n, sr, cfg["max_shift"], rng)
        map_path = os.path.join(tmp_dir, "timemap.txt")
        with open(map_path, "w", encoding="utf-8") as f:
            f.write(timemap)

        out_wav = os.path.join(tmp_dir, "out.wav")
        run_rubberband_timemap(in_wav, out_wav, map_path, n / sr, rubberband)

        # 校验输出时长: 总时长应不变(组两端不动), 允许 ffmpeg/rubberband 的少量误差
        out_n = sf.info(out_wav).frames
        if abs(out_n - n) / n > 0.02:
            raise RuntimeError(f"输出时长异常: 期望 {n}, 得到 {out_n}")

        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        encode_to_m4a(out_wav, out_path, ffmpeg)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return None


def _worker(task):
    src, out_path, seed, cfg, ffmpeg, rubberband = task
    rng = random.Random(seed)
    try:
        err = process_one(src, out_path, rng, cfg, ffmpeg, rubberband)
        return (Path(src).stem, err)
    except Exception:
        return (Path(src).stem, traceback.format_exc())


def list_audio_files(directory):
    out = {}
    for p in sorted(Path(directory).iterdir()):
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
            out.setdefault(p.stem, p)
    return out


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser(description="时间错位数据集生成 (rubberband --timemap)")
    p.add_argument("--ori-dir", type=str,
                   default=str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/data/audio_ori")
    p.add_argument("--out-dir", type=str,
                   default=str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/data/audio_timeshift")
    p.add_argument("--id-list", type=str,
                   default=str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/data/cache/ids.txt",
                   help="只处理这个文件里的 id(默认用预处理定下的那批)")
    p.add_argument("--min-seg-s", type=float, default=0.25, help="最段长(秒)")
    p.add_argument("--max-shift", type=float, default=0.30,
                   help="连接点偏移上限(占相邻两段总长的比例)")
    p.add_argument("--max-global-shift", type=float, default=0.5,
                   help="整首音频整体前后平移的最大幅度(秒), 0=关闭")
    p.add_argument("--pad-sec", type=float, default=2.0,
                   help="前后各补多少秒静音再处理(默认 2)。这批数据有有声片段紧贴开头/结尾, "
                        "不 pad 时整体平移会把边界真实音频切掉。补的静音保留在输出里(输出变长 2*pad 秒)")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--limit", type=int, default=None, help="只处理前 N 个(测试用)")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--seed", type=int, default=None, help="全局随机种子(会和文件名 hash 混合)")
    p.add_argument("--skip-existing", action="store_true", default=True)
    p.add_argument("--no-skip-existing", dest="skip_existing", action="store_false")
    p.add_argument("--ffmpeg", type=str, default="ffmpeg")
    p.add_argument("--rubberband", type=str, default=None)
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")

    ffmpeg = resolve_ffmpeg(args.ffmpeg)
    rubberband = resolve_rubberband(args.rubberband)
    log.info("rubberband: %s", rubberband)

    ori_dir = Path(args.ori_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    file_map = list_audio_files(ori_dir)
    if not file_map:
        raise RuntimeError(f"{ori_dir} 下没有音频")

    # 决定要处理的 id: 给了 --id-list 就按它(顺序无关), 否则处理 ori 目录下全部
    if args.id_list and Path(args.id_list).is_file():
        want = [ln.strip() for ln in open(args.id_list, encoding="utf-8") if ln.strip()]
        ids = [i for i in want if i in file_map]
        log.info("按 id-list %s 过滤: %d/%d 个", args.id_list, len(ids), len(want))
    else:
        ids = sorted(file_map)
    if args.num_shards > 1:
        if not (0 <= args.shard < args.num_shards):
            raise RuntimeError(f"--shard {args.shard} 必须在 [0, {args.num_shards})")
        ids = ids[args.shard::args.num_shards]

    cfg = {"min_seg_s": args.min_seg_s, "max_shift": args.max_shift,
           "max_global_shift": args.max_global_shift, "pad_sec": args.pad_sec}
    tasks, skipped = [], 0
    for idx, sid in enumerate(ids):
        if args.limit and len(tasks) >= args.limit:
            break
        out_path = out_dir / f"{sid}.m4a"
        if args.skip_existing and out_path.exists():
            skipped += 1
            continue
        tasks.append((str(file_map[sid]), str(out_path),
                      id_seed(sid, args.seed), cfg, ffmpeg, rubberband))

    log.info("待处理 %d (shard %d/%d), 跳过 %d", len(tasks), args.shard, args.num_shards, skipped)
    done = failed = 0
    total = len(tasks)

    if args.workers <= 1:
        for t in tasks:
            name, err = _worker(t)
            if err is None:
                done += 1
                log.info("[%d/%d] %s 完成", done + failed, total, name)
            else:
                failed += 1
                log.warning("[%d/%d] %s 失败:\n%s", done + failed, total, name, err)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(_worker, t) for t in tasks]
            for fut in as_completed(futures):
                name, err = fut.result()
                if err is None:
                    done += 1
                    log.info("[%d/%d] %s 完成", done + failed, total, name)
                else:
                    failed += 1
                    log.warning("[%d/%d] %s 失败:\n%s", done + failed, total, name, err)

    log.info("完成: 生成 %d, 跳过 %d, 失败 %d", done, skipped, failed)


if __name__ == "__main__":
    main()
