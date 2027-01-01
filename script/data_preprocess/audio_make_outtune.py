#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
跑调模拟脚本 (rubberband)

功能:
  1. 遍历 <ori-dir> 下所有音频, 每个音频对应 <f0-dir> 下的同名 .csv f0 文件。
  2. 从 f0 中寻找"稳定音高片段": 连续 200ms 内频率变化 < 1/2 个半音。
  3. 以每个稳定片段的结束位置作为分割点, 把整段音频切成若干片段(约一个音符一段)。
  4. 对每个片段随机升降 0~2 个半音(随机浮点数, 方向随机)。
  5. 用 rubberband 的 --pitchmap 一次性连续处理整段音频: 逐段指定音高偏移,
     rubberband 在边界处平滑过渡 —— 中间没有物理拼接点, 因此不会破音。
  6. 输出 {音频id}.m4a。

并行:
  - `--workers N` 用多进程并行处理(每个文件一个任务, CPU 密集, 默认 = 核数)。
  - `--shard/--num-shards` 仍可用于跨机/手动切分(与 --workers 可叠加)。

用法示例:
  python audio_make_outtune.py --limit 5                       # 只处理前 5 个, 测试用
  python audio_make_outtune.py --workers 16                    # 16 进程并行
"""

import argparse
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
from numpy.lib.stride_tricks import sliding_window_view

log = logging.getLogger("audio_make_outtune")

AUDIO_EXTS = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac", ".wma"}

# f0 csv 由 pitch/inference.py::save_csv_pitch 生成, 帧间隔固定 10ms
F0_HOP_S = 0.01


# --------------------------------------------------------------------------- #
# f0 解析与分割点计算
# --------------------------------------------------------------------------- #
def parse_f0_csv(csv_path):
    """读取 f0 csv(格式同 pitch/inference.py::save_csv_pitch), 返回 f0 数组(Hz)。

    每行形如 "<m>m <s>s <ms>,<f0>", 时间 = 行号 * 10ms, f0 为整数 Hz。
    """
    f0 = []
    with open(csv_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            f0.append(int(line.rsplit(",", 1)[-1]))
    return np.asarray(f0, dtype=np.float64)


def find_split_times(f0, hop=F0_HOP_S, stable_ms=0.2, max_semitone=0.5):
    """从 f0 序列中找"稳定音高片段"的结束时刻作为分割点(单位: 秒)。

    稳定判定: 一个长度为 stable_ms(单位秒, 默认 0.2s=200ms)的滑窗内, 音高的半音变化范围
    < max_semitone(默认 0.5 个半音)。把连续稳定的滑窗合并为稳定片段, 其结束时刻
    (最后一个稳定滑窗的右边界)即为分割点 —— 即"音符"结束、进入下一音高的位置。

    f0 <= 0 视为无音高(发声间隙), 该窗口一律判为不稳定, 自然成为分割点。
    """
    n = len(f0)
    win = max(2, int(round(stable_ms / hop)))
    if n <= win:
        return []

    st = np.full(n, np.nan, dtype=np.float64)
    pos = f0 > 0
    st[pos] = 12.0 * np.log2(f0[pos])

    windows = sliding_window_view(st, win)  # (n-win+1, win)
    with np.errstate(invalid="ignore"):
        wmin = np.nanmin(windows, axis=1)
        wmax = np.nanmax(windows, axis=1)
    valid = ~np.isnan(windows).any(axis=1)  # 窗内不能有发声间隙
    stable = valid & ((wmax - wmin) < max_semitone)

    split_times = []
    i = 0
    m = len(stable)
    while i < m:
        if not stable[i]:
            i += 1
            continue
        j = i
        while j + 1 < m and stable[j + 1]:
            j += 1
        end_frame = j + win
        split_times.append(end_frame * hop)
        i = j + 1
    return split_times


def build_bounds(split_times, duration, min_seg_s=0.05):
    """把分割时间点整理成片段边界(秒, 含 0 与末尾), 过滤过近的分割点。"""
    pts = [0.0]
    for t in split_times:
        if t <= min_seg_s or t >= duration - min_seg_s:
            continue
        if t - pts[-1] >= min_seg_s:
            pts.append(t)
    pts.append(duration)
    return pts


# --------------------------------------------------------------------------- #
# 外部工具定位与调用
# --------------------------------------------------------------------------- #
def resolve_ffmpeg(ffmpeg_arg):
    if ffmpeg_arg and shutil.which(ffmpeg_arg):
        return ffmpeg_arg
    if shutil.which("ffmpeg"):
        return "ffmpeg"
    raise RuntimeError("未找到 ffmpeg, 请安装或通过 --ffmpeg 指定路径")


def resolve_rubberband(rb_arg):
    """定位 rubberband 可执行文件(命令行版, 需支持 --pitchmap)。"""
    candidates = []
    if rb_arg:
        candidates.append(rb_arg)
    candidates.append(shutil.which("rubberband") or "")
    candidates.append("/usr/bin/rubberband")
    for c in candidates:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    raise RuntimeError(
        "未找到 rubberband 命令行工具(需支持 --pitchmap), 请 `apt install rubberband-cli` "
        "或通过 --rubberband 指定路径"
    )


def decode_to_wav(src, dst_wav, ffmpeg):
    """解码任意音频到 16-bit PCM wav(保持原采样率与声道)。"""
    cmd = [ffmpeg, "-y", "-i", str(src), "-vn", "-acodec", "pcm_s16le", str(dst_wav)]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"ffmpeg 解码失败: {e.stderr.strip()[-500:]}")


def encode_to_m4a(src_wav, dst_m4a, ffmpeg):
    cmd = [ffmpeg, "-y", "-i", str(src_wav), "-vn", "-c:a", "aac", "-b:a", "192k", str(dst_m4a)]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"ffmpeg 转 m4a 失败: {e.stderr.strip()[-500:]}")


def run_rubberband_pitchmap(in_wav, out_wav, map_path, rubberband, formant=True, crisp=5):
    """用 rubberband --pitchmap 一次性连续处理整段音频。"""
    cmd = [rubberband, "--pitchmap", str(map_path), "--crisp", str(crisp)]
    if formant:
        cmd.append("--formant")
    cmd += [str(in_wav), str(out_wav)]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"rubberband 失败: {e.stderr.strip()[-500:]}")


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #
def list_audio_files(directory):
    files = []
    for p in sorted(Path(directory).iterdir()):
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
            files.append(p)
    return files


# --------------------------------------------------------------------------- #
# 单个文件的跑调处理
# --------------------------------------------------------------------------- #
def process_one(src, f0_csv, out_path, rng, cfg, ffmpeg, rubberband):
    """对一个音频做完整处理, 返回 None 表示成功, 否则返回错误信息字符串。

    每个任务独立创建临时目录, 避免多进程并发时文件名冲突。
    """
    f0 = parse_f0_csv(f0_csv)
    if f0.size == 0:
        return "f0 为空"

    duration = f0.size * F0_HOP_S
    # cfg["stable_ms"] 单位是毫秒, find_split_times 的 stable_ms 单位是秒, 需换算
    split_times = find_split_times(
        f0, hop=F0_HOP_S, stable_ms=cfg["stable_ms"] / 1000.0,
        max_semitone=cfg["max_semitone"])
    bounds = build_bounds(split_times, duration, min_seg_s=cfg["min_seg_s"])
    n_seg = len(bounds) - 1

    # 每个片段(音符)随机升降 0~max_shift 半音, 方向随机
    shifts = [rng.uniform(-cfg["max_shift"], cfg["max_shift"]) for _ in range(n_seg)]

    tmp_dir = tempfile.mkdtemp(prefix="outtune_")
    try:
        # 1) 解码到 wav, 取采样率
        in_wav = os.path.join(tmp_dir, "in.wav")
        decode_to_wav(src, in_wav, ffmpeg)
        sr = sf.info(in_wav).samplerate

        # 2) 生成 pitch map: 每个片段起点处设置该片段的半音偏移(段内保持, 边界平滑过渡)
        map_path = os.path.join(tmp_dir, "pitchmap.txt")
        with open(map_path, "w", encoding="utf-8") as f:
            for k in range(n_seg):
                frame = int(round(bounds[k] * sr))
                f.write(f"{frame} {shifts[k]:.6f}\n")

        # 3) rubberband 连续变调
        out_wav = os.path.join(tmp_dir, "out.wav")
        run_rubberband_pitchmap(in_wav, out_wav, map_path, rubberband,
                                formant=cfg["formant"], crisp=cfg["crisp"])

        # 4) 编码 m4a
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        encode_to_m4a(out_wav, out_path, ffmpeg)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return None


def _process_worker(task):
    """多进程 worker 入口, 返回 (文件名, 错误信息或 None)。"""
    src, f0_csv, out_path, seed, cfg, ffmpeg, rubberband = task
    rng = random.Random(seed)
    try:
        err = process_one(src, f0_csv, out_path, rng, cfg, ffmpeg, rubberband)
        return (Path(src).stem, err)
    except Exception:
        return (Path(src).stem, traceback.format_exc())


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(description="跑调模拟 (rubberband --pitchmap)")
    parser.add_argument("--ori-dir", type=str,
                        default=str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/data/audio_ori",
                        help="原始音频目录")
    parser.add_argument("--f0-dir", type=str,
                        default=str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/data/audio_f0",
                        help="f0 csv 目录(与音频同名)")
    parser.add_argument("--out-dir", type=str,
                        default=str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/data/audio_outtune",
                        help="输出目录, 生成 {音频id}.m4a")
    parser.add_argument("--id-list", type=str, default=None,
                        help="只处理这个文件里的 id(每行一个)。不传=处理 ori-dir 下全部")
    parser.add_argument("--stable-ms", type=float, default=200.0,
                        help="稳定音高片段的最短持续时长(毫秒)")
    parser.add_argument("--max-semitone", type=float, default=0.5,
                        help="判定稳定的最大音高变化(半音)")
    parser.add_argument("--max-shift", type=float, default=2.0,
                        help="每个片段随机升降的最大幅度(半音)")
    parser.add_argument("--min-seg-s", type=float, default=0.05,
                        help="片段最小时长(秒), 过滤过近的分割点")
    parser.add_argument("--no-formant", dest="formant", action="store_false",
                        help="关闭 rubberband 共振峰保持(人声默认开启, 音色更自然)")
    parser.add_argument("--crisp", type=int, default=5,
                        help="rubberband crispness (0~6, 默认 5)")
    parser.add_argument("--workers", type=int, default=os.cpu_count(),
                        help="多进程并行数(默认 = CPU 核数)")
    parser.add_argument("--limit", type=int, default=None,
                        help="只处理前 N 个文件(测试用, 默认全部)")
    parser.add_argument("--shard", type=int, default=0,
                        help="本进程负责的切片编号(0 起, 配合 --num-shards 切分)")
    parser.add_argument("--num-shards", type=int, default=1, help="总切片数")
    parser.add_argument("--seed", type=int, default=None, help="随机种子(可复现)")
    parser.add_argument("--skip-existing", action="store_true", default=True,
                        help="跳过已存在的输出文件(断点续跑)")
    parser.add_argument("--no-skip-existing", dest="skip_existing", action="store_false")
    parser.add_argument("--ffmpeg", type=str, default="ffmpeg", help="ffmpeg 路径")
    parser.add_argument("--rubberband", type=str, default=None, help="rubberband 路径")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    ffmpeg = resolve_ffmpeg(args.ffmpeg)
    rubberband = resolve_rubberband(args.rubberband)
    log.info("ffmpeg: %s", ffmpeg)
    log.info("rubberband: %s", rubberband)
    log.info("workers: %d", args.workers)

    ori_dir = Path(args.ori_dir)
    f0_dir = Path(args.f0_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_files = list_audio_files(ori_dir)
    if not all_files:
        raise RuntimeError(f"{ori_dir} 下没有找到音频文件")

    # 只处理指定 id(每行一个, 顺序无关); 不传则处理 ori-dir 下全部
    if args.id_list:
        want = [ln.strip() for ln in open(args.id_list, encoding="utf-8") if ln.strip()]
        by_stem = {p.stem: p for p in all_files}
        miss = [i for i in want if i not in by_stem]
        if miss:
            log.warning("id-list 里 %d 个 id 在 %s 找不到音频(例: %s)",
                        len(miss), ori_dir, ", ".join(miss[:3]))
        all_files = [by_stem[i] for i in want if i in by_stem]
        log.info("按 id-list %s 过滤: %d 个", args.id_list, len(all_files))

    if args.num_shards > 1:
        if not (0 <= args.shard < args.num_shards):
            raise RuntimeError(f"--shard {args.shard} 必须在 [0, {args.num_shards}) 内")
        all_files = all_files[args.shard::args.num_shards]

    # 组装任务列表(先过滤无 f0 / 已存在的)
    cfg = {
        "stable_ms": args.stable_ms,
        "max_semitone": args.max_semitone,
        "max_shift": args.max_shift,
        "min_seg_s": args.min_seg_s,
        "formant": args.formant,
        "crisp": args.crisp,
    }
    tasks = []
    skipped = 0
    for idx, src in enumerate(all_files):
        if args.limit and len(tasks) >= args.limit:
            break
        src_name = src.stem
        f0_csv = f0_dir / f"{src_name}.csv"
        out_path = out_dir / f"{src_name}.m4a"

        if not f0_csv.exists():
            log.warning("%s 缺少 f0, 跳过", src_name)
            skipped += 1
            continue
        if args.skip_existing and out_path.exists():
            skipped += 1
            continue
        # 每个文件独立种子: 基础种子 + 文件序号, 保证可复现且互不相同
        seed = None if args.seed is None else args.seed + idx
        tasks.append((str(src), str(f0_csv), str(out_path), seed, cfg, ffmpeg, rubberband))

    log.info("待处理任务: %d (shard %d/%d), 跳过: %d", len(tasks), args.shard, args.num_shards, skipped)

    done = 0
    failed = 0
    total = len(tasks)

    if args.workers <= 1:
        # 单进程顺序执行(便于调试, 能看到完整 traceback)
        for task in tasks:
            name, err = _process_worker(task)
            if err is None:
                done += 1
                log.info("[%d/%d] %s 完成", done + failed, total, name)
            else:
                failed += 1
                log.warning("[%d/%d] %s 失败:\n%s", done + failed, total, name, err)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(_process_worker, t) for t in tasks]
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
