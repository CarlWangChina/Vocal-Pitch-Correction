#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""audio_align 数据预处理: 为三个数据集抽取 hubert / whisper / f0 / RVQ 码。

对应 todolist 第 3 条。三个数据集在模型里的角色:

    timeshift  data/audio_timeshift  原音频输入位   需要 hubert whisper f0 rvq
    outtune    data/audio_outtune    参考音频输出位 需要 hubert whisper f0 rvq
    ori        data/audio_ori        对齐音频输出位 只需要 rvq

RVQ 用的是 Mimi(12.5Hz, 8 层码本), 原因见 mimi_codec.py 顶部说明 ——
MiniMax Music 3 没有释出 audio -> RVQ 的 encoder, 那套 25Hz RVQ 只能生成不能分析。

帧率: hubert/whisper 50Hz, f0 100Hz, RVQ 12.5Hz, 整除比 4 和 8。
**RVQ 帧数是基准, 任何情况下不重采样**; samoye 侧特征按 --grid 决定是原生存还是
先贴到 RVQ 网格上(见 frame_rate.py)。

产物: <cache>/<dataset>/<id>.npz, 一首歌一个文件。

用法:
    # 1) 先跑 ori + outtune(此时 audio_timeshift 还没生成), 顺便定下子集 id 列表
    python preprocess_align.py --datasets ori,outtune --limit 800

    # 2) 用 <cache>/ids.txt 生成 audio_timeshift 后, 补跑 timeshift
    python preprocess_align.py --datasets timeshift

    # Mimi 编解码自检(听感确认 RVQ 保真度)
    python preprocess_align.py --selftest /path/to/x.mp3 --selftest-out /tmp/mimi.wav
"""

import os

# 必须在 import torch 之前设置。torch 默认按 nproc 开 OpenMP 线程, 7 个进程各开 72 条
# = 504 条线程抢 72 个核, 实测 load average 冲到 170、吞吐比单进程还慢 5 倍。
# 由启动脚本按 nproc/shard 数算好后通过 ALIGN_NUM_THREADS 传进来。
_THREADS = os.environ.get("ALIGN_NUM_THREADS", "4")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, _THREADS)

import argparse  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import random  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(int(_THREADS))

sys.path.insert(0, str(Path(__file__).resolve().parent))

from frame_rate import (  # noqa: E402
    CODEC_RATE, F0_RATE, FEAT_RATE, SR16, SR24, fit_to_codec_grid, rate_report,
)
from mimi_codec import MimiCodec  # noqa: E402
from samoye_feats import SamoyeExtractor  # noqa: E402

log = logging.getLogger("preprocess_align")

DEFAULT_ROOT = Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))
AUDIO_EXTS = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac", ".wma"}

# 数据集 -> (相对 root 的音频目录, 需要的特征)
DATASETS = {
    "timeshift": ("data/audio_timeshift", ("ppg", "vec", "f0", "codes")),
    # ext 语料(px32k 等, md5 命名)时代: ot 槽 = outtune_ext, ts 槽 = timeshift_svc_ext,
    # ori = audio_ori(已按 hash 入库的 ext 全量)。
    "outtune": ("data/audio_outtune_ext", ("ppg", "vec", "f0")),
    # 跑调 + 加噪: ot 槽的抗噪版。rvq 第四代训练只读 ppg/vec/f0/pd/mel + rvq_codes,
    # 不读 Mimi 的 codes, 故这里不抽 codes(省一笔编码时间与空间)。
    "outtune_noise": ("data/audio_outtune_noise", ("ppg", "vec", "f0")),
    # 跑调 + 换音色: 在 outtune 基础上用 samoye 把音色换成另一个人(参考取自 audio_ori_old 的
    # 中间 30s 有声片段)。与 outtune_noise 一样, rvq 第四代只读 ppg/vec/f0/pd/mel + rvq_codes,
    # 不需要 Mimi 的 codes。
    "outtune_svc": ("data/audio_outtune_svc", ("ppg", "vec", "f0")),
    # 时间偏移 + 换音色: 在 timeshift 基础上换音色。ts 槽的换音色版 —— 训练时
    # ts_route=timeshift_svc 逼模型从 ot 槽取音色(2026-10-07, 用户指令)。
    "timeshift_svc": ("data/audio_timeshift_svc_ext", ("ppg", "vec", "f0")),
    # ori 需要 f0: 作为模型 f0 输出头的训练目标(输出音频的 f0)
    "ori": ("data/audio_ori", ("codes", "f0")),
}

# 允许 --datasets 显式点名的集合。默认值(args.datasets 的 default)不含 outtune_noise,
# 保证老命令行为不变; 要处理抗噪数据必须显式传 --datasets ...,outtune_noise。
KNOWN_DATASETS = tuple(DATASETS)


# --------------------------------------------------------------------------- #
# 音频读取
# --------------------------------------------------------------------------- #
def decode_audio(src, sr, ffmpeg="ffmpeg"):
    """用 ffmpeg 解码成单声道 float32 波形(走管道, 不落临时文件)。

    数据集里是 mp3 / m4a, soundfile 读不了 AAC, librosa 的 audioread 后备在
    0.11 里也已经移除, 所以统一交给 ffmpeg。
    """
    cmd = [ffmpeg, "-v", "error", "-i", str(src), "-vn",
           "-ac", "1", "-ar", str(sr), "-f", "f32le", "-acodec", "pcm_f32le", "-"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg 解码失败({src}): {proc.stderr.decode(errors='replace')[-400:]}")
    wav = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    if wav.size == 0:
        raise RuntimeError(f"解码结果为空: {src}")
    return np.clip(wav, -1.0, 1.0)


def list_audio_files(directory):
    """返回 {文件名(不含扩展名): 路径}。"""
    d = Path(directory)
    if not d.is_dir():
        return {}
    out = {}
    for p in sorted(d.iterdir()):
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
            out.setdefault(p.stem, p)
    return out


def _pool_to_model_grid(x, src_rate, model_rate=25.0):
    """把 (T,) / (T, D) 特征均值池化到 25Hz 模型网格(向下取整帧数, 与 dataset._pool 的
    取前 n*r 行语义对齐: 多余的尾行训练端也读不到, 直接丢掉不改变训练看到的值)。"""
    r = src_rate / model_rate
    if abs(r - round(r)) > 1e-9:
        raise ValueError(f"帧率 {src_rate} 不是 {model_rate} 的整数倍")
    r = int(round(r))
    x = np.asarray(x)
    n = x.shape[0] // r
    x = x[: n * r]
    if x.ndim == 1:
        return x.reshape(n, r).mean(axis=1)
    return x.reshape(n, r, x.shape[1]).mean(axis=1)


# --------------------------------------------------------------------------- #
# id 子集
# --------------------------------------------------------------------------- #
def build_id_list(file_maps, limit, select, seed):
    """取各数据集 id 的交集(训练需要三元组配对), 再按 limit 抽子集。"""
    ids = None
    for name, fm in file_maps.items():
        s = set(fm)
        ids = s if ids is None else (ids & s)
    ids = sorted(ids or [])
    if limit and limit < len(ids):
        if select == "random":
            rng = random.Random(seed)
            ids = sorted(rng.sample(ids, limit))
        else:
            ids = ids[:limit]
    return ids


def load_id_list(path):
    with open(path, "r", encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]


def save_id_list(path, ids):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(ids) + "\n")


# --------------------------------------------------------------------------- #
# 单个 (dataset, id) 的处理
# --------------------------------------------------------------------------- #
def extract_one(src, feats, extractor, codec, grid, ffmpeg):
    """解码 + 抽特征, 返回 (arrays dict, meta dict)。"""
    need16 = bool({"ppg", "vec", "f0"} & set(feats))
    need24 = "codes" in feats

    # 两个采样率的解码互不依赖, 并行省掉一半 IO 等待
    with ThreadPoolExecutor(max_workers=2) as pool:
        fut16 = pool.submit(decode_audio, src, SR16, ffmpeg) if need16 else None
        fut24 = pool.submit(decode_audio, src, SR24, ffmpeg) if need24 else None
        wav16 = fut16.result() if fut16 else None
        wav24 = fut24.result() if fut24 else None

    arrays, meta = {}, {}
    duration = (wav24.shape[0] / SR24) if wav24 is not None else (wav16.shape[0] / SR16)

    codes = codec.encode(wav24) if need24 else None
    n_codes = codes.shape[1] if codes is not None else None

    ppg = extractor.ppg(wav16) if "ppg" in feats else None
    vec = extractor.vec(wav16) if "vec" in feats else None
    f0 = pd = None
    if "f0" in feats:
        f0, pd = extractor.f0(wav16)

    n_ppg = 0 if ppg is None else len(ppg)
    n_vec = 0 if vec is None else len(vec)
    n_f0 = 0 if f0 is None else len(f0)
    log.debug("%s %s", Path(src).stem, rate_report(n_ppg, n_vec, n_f0, n_codes or 0))

    # 各路特征换算成秒后应该基本一致(实测差 < 0.05s)。差太多说明某一路解码或提取炸了,
    # 批量跑的时候这种静默错误最难发现, 所以显式告警。
    spans = [(n / r) for n, r in ((n_ppg, FEAT_RATE), (n_vec, FEAT_RATE),
                                  (n_f0, F0_RATE), (n_codes or 0, CODEC_RATE)) if n]
    if spans and max(spans) - min(spans) > 0.5:
        log.warning("%s 各路帧数不一致: %s", Path(src).stem,
                    rate_report(n_ppg, n_vec, n_f0, n_codes or 0))

    if grid == "codec":
        if n_codes is None:
            raise RuntimeError("--grid codec 需要 codes 作为基准帧数, 但该数据集不抽 rvq")
        if ppg is not None:
            ppg = fit_to_codec_grid(ppg, FEAT_RATE, n_codes, "mean")
        if vec is not None:
            vec = fit_to_codec_grid(vec, FEAT_RATE, n_codes, "mean")
        if f0 is not None:
            f0 = fit_to_codec_grid(f0, F0_RATE, n_codes, "mean")
            pd = fit_to_codec_grid(pd, F0_RATE, n_codes, "mean")

    elif grid == "model25":
        # ext 短句语料省体积模式(2026-10-15): ppg/vec 直接均值池化到 25Hz 模型网格落盘,
        # mel 由 add_align_mel 同样池化; f0/pd **保持 100Hz**(f0_to_bins 的 unvoiced 门控
        # 需要原始 4 子帧, 池化会抹掉)。与训练端读取语义严格等价: dataset._pool(x,2,n)
        # 取前 2n 行两两均值 == 先池化到 ceil(T/2) 帧再取前 n 帧(见 pilot 验证脚本)。
        # 省体积: ppg/vec 减半、mel 减 3/4, 每 id 2.8MB -> ~1.28MB, 87 万全量 2.4TB -> ~1.1TB。
        if ppg is not None:
            ppg = _pool_to_model_grid(ppg, FEAT_RATE)
        if vec is not None:
            vec = _pool_to_model_grid(vec, FEAT_RATE)

    if codes is not None:
        arrays["codes"] = codes
    if ppg is not None:
        arrays["ppg"] = ppg.astype(np.float16)
    if vec is not None:
        arrays["vec"] = vec.astype(np.float16)
    if f0 is not None:
        arrays["f0"] = f0.astype(np.float32)
        arrays["pd"] = pd.astype(np.float16)

    meta.update(
        src=str(src),
        duration_s=round(float(duration), 3),
        grid=grid,
        codec="mimi",
        codec_frame_rate=CODEC_RATE,
        num_quantizers=int(codes.shape[0]) if codes is not None else None,
        n_codes=n_codes,
        feat_rate=CODEC_RATE if grid == "codec" else FEAT_RATE,
        f0_rate=CODEC_RATE if grid == "codec" else F0_RATE,
        grid_fused=bool(grid == "model25"),
        ppg_rate=25.0 if grid == "model25" else (CODEC_RATE if grid == "codec" else FEAT_RATE),
        f0_rate_100=100.0 if grid == "model25" else None,
    )
    return arrays, meta


def save_npz(path, arrays, meta):
    """先写临时文件再 rename, 避免中断留下半个 npz 被下次误当成已完成。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".npz.tmp")
    with open(tmp, "wb") as f:
        np.savez(f, meta=np.asarray(json.dumps(meta, ensure_ascii=False)), **arrays)
    os.replace(tmp, path)


# --------------------------------------------------------------------------- #
# Mimi 自检
# --------------------------------------------------------------------------- #
def run_selftest(args):
    import soundfile as sf

    codec = MimiCodec(args.mimi_dir, device=f"cuda:{args.gpu}",
                      num_quantizers=args.num_quantizers, half=args.codec_fp16,
                      chunk_s=args.chunk_s, warmup_s=args.warmup_s)
    wav = decode_audio(args.selftest, SR24, args.ffmpeg)
    if args.selftest_seconds > 0:
        wav = wav[: int(args.selftest_seconds * SR24)]

    t0 = time.time()
    codes = codec.encode(wav)
    enc_s = time.time() - t0
    log.info("codes shape=%s dtype=%s 范围=[%d, %d] 编码耗时 %.2fs (音频 %.1fs)",
             codes.shape, codes.dtype, codes.min(), codes.max(), enc_s, wav.shape[0] / SR24)
    log.info("帧率核对: %d 帧 / %.2fs = %.3f Hz (应为 %.1f)",
             codes.shape[1], wav.shape[0] / SR24,
             codes.shape[1] / (wav.shape[0] / SR24), CODEC_RATE)

    # 分块编码是否等价于整段编码
    if args.chunk_s > 0 and wav.shape[0] / SR24 > args.chunk_s:
        whole = MimiCodec(args.mimi_dir, device=f"cuda:{args.gpu}",
                          num_quantizers=args.num_quantizers, half=args.codec_fp16, chunk_s=0)
        ref = whole.encode(wav)
        same = float((ref == codes).mean())
        log.info("分块 vs 整段编码一致率: %.4f%%", same * 100)

    if args.selftest_out:
        rec = codec.decode(codes)
        sf.write(args.selftest_out, rec, SR24)
        log.info("重建音频已写出: %s (拿去和原音频对比听感)", args.selftest_out)


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser(description="audio_align 数据预处理(hubert/whisper/f0/rvq)")
    p.add_argument("--root", type=str, default=str(DEFAULT_ROOT), help="工程根目录")
    p.add_argument("--cache-dir", type=str, default=None,
                   help="中间数据输出目录(默认 <root>/data/cache)")
    p.add_argument("--samoye", type=str, default=None, help="samoye 目录(默认 <root>/samoye)")
    p.add_argument("--mimi-dir", type=str, default=None, help="Mimi 权重目录(默认 <root>/models/mimi)")
    p.add_argument("--datasets", type=str, default="timeshift,outtune,ori",
                   help="要处理的数据集, 逗号分隔: timeshift/outtune/ori")

    p.add_argument("--grid", type=str, default="native", choices=["native", "codec", "model25"],
                   help="samoye 特征的存储帧率: native=50/100Hz 原生(可逆, 体积大); "
                        "codec=先均值池化到 12.5Hz RVQ 网格(体积 1/4); "
                        "model25=ppg/vec 池化到 25Hz 模型网格、f0/pd 保持 100Hz "
                        "(ext 短句省体积模式, 与训练端读取严格等价)")
    p.add_argument("--num-quantizers", type=int, default=8, help="Mimi 取前几层码本")
    p.add_argument("--chunk-s", type=float, default=120.0, help="Mimi 分块编码长度(秒), 0=不分块")
    p.add_argument("--warmup-s", type=float, default=24.0,
                   help="Mimi 分块的左侧 warmup 上下文(秒), 需 > 20s 注意力窗")
    p.add_argument("--codec-fp16", action="store_true",
                   help="Mimi 用 fp16(默认 fp32)。fp16 的码与 fp32 有 ~1.9%% 差异, "
                        "而编码一首歌本来就只要 1s, 不值得省")

    p.add_argument("--id-list", type=str, default=None, help="指定 id 列表文件(默认 <cache>/ids.txt)")
    p.add_argument("--rebuild-id-list", action="store_true", help="重新生成 id 列表(会覆盖)")
    p.add_argument("--limit", type=int, default=None, help="子集大小(只在生成 id 列表时生效)")
    p.add_argument("--select", type=str, default="first", choices=["first", "random"],
                   help="子集抽取方式")
    p.add_argument("--seed", type=int, default=0, help="--select random 的种子")

    p.add_argument("--gpu", type=int, default=0, help="GPU 号(多卡请配合 CUDA_VISIBLE_DEVICES 用 0)")
    p.add_argument("--shard", type=int, default=0, help="本进程负责的切片编号")
    p.add_argument("--num-shards", type=int, default=1, help="总切片数")
    p.add_argument("--skip-existing", action="store_true", default=True, help="跳过已有产物")
    p.add_argument("--no-skip-existing", dest="skip_existing", action="store_false")
    p.add_argument("--ffmpeg", type=str, default="ffmpeg")
    p.add_argument("--debug", action="store_true")

    p.add_argument("--build-ids-only", action="store_true",
                   help="只生成 id 列表就退出(多卡启动前先跑一次, 免得各进程抢着建)")
    p.add_argument("--selftest", type=str, default=None, help="对单个音频做 Mimi 编解码自检")
    p.add_argument("--selftest-out", type=str, default=None, help="自检重建音频输出路径")
    p.add_argument("--selftest-seconds", type=float, default=0, help="自检只取前 N 秒, 0=整首")
    args = p.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S",
    )
    # crepe 依赖 numba, 它在 DEBUG 级别会把每条字节码的编译过程都打出来, 淹没有用信息
    for noisy in ("numba", "numba.core", "librosa", "matplotlib", "urllib3", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    log.info("CPU 线程数 %s (ALIGN_NUM_THREADS)", _THREADS)

    root = Path(args.root)
    cache = Path(args.cache_dir) if args.cache_dir else root / "data" / "cache"
    samoye = Path(args.samoye) if args.samoye else root / "samoye"
    mimi_dir = Path(args.mimi_dir) if args.mimi_dir else root / "models" / "mimi"
    args.mimi_dir = mimi_dir

    if args.selftest:
        run_selftest(args)
        return

    names = [x.strip() for x in args.datasets.split(",") if x.strip()]
    unknown = [n for n in names if n not in KNOWN_DATASETS]
    if unknown:
        raise SystemExit(f"未知数据集: {unknown}, 可选 {list(KNOWN_DATASETS)}")

    # 防呆: model25 网格下, 目录里已有的 native 网格 npz 会被 skip-existing 当成品跳过,
    # 造成「同目录两种网格混存」。发现 native npz 直接拒绝启动(报出数量与例子)。
    if args.grid == "model25" and args.skip_existing:
        cache_chk = Path(args.cache_dir) if args.cache_dir else root / "data" / "cache"
        stale = []
        for n in names:
            d = cache_chk / n
            if not d.is_dir():
                continue
            cnt = 0
            for p in sorted(d.glob("*.npz"))[:200]:
                try:
                    with np.load(p, allow_pickle=False) as z:
                        if "ppg" in z.files and "rvq_codes" in z.files \
                                and z["ppg"].shape[0] >= 2 * z["rvq_codes"].shape[1]:
                            cnt += 1
                except Exception:  # noqa: BLE001
                    pass
                if cnt >= 3:
                    break
            if cnt:
                stale.append(f"{n}: {cnt}+")
        if stale:
            raise SystemExit(
                f"--grid model25 与已有 native 网格缓存冲突({', '.join(stale)}...)。"
                f"先清掉对应目录的旧 npz 再跑(混存会让 skip-existing 永久跳过 native 版)。")

    file_maps = {}
    for n in names:
        sub, _ = DATASETS[n]
        fm = list_audio_files(root / sub)
        if not fm:
            raise SystemExit(
                f"{root / sub} 下没有音频。若 audio_timeshift 还没生成(todolist 第 1 步), "
                f"先用 --datasets ori,outtune 跑, 之后再补 timeshift。")
        file_maps[n] = fm
        log.info("%-9s %-28s %d 个文件", n, sub, len(fm))

    # ---- id 列表: 一旦定下就复用, 保证三个数据集处理的是同一批歌 ----
    id_list_path = Path(args.id_list) if args.id_list else cache / "ids.txt"
    if id_list_path.exists() and not args.rebuild_id_list:
        ids = load_id_list(id_list_path)
        log.info("复用 id 列表 %s: %d 个", id_list_path, len(ids))
        missing = {n: [i for i in ids if i not in fm] for n, fm in file_maps.items()}
        for n, ms in missing.items():
            if ms:
                log.warning("%s 缺少 %d 个 id(如 %s), 这些会被跳过", n, len(ms), ms[:3])
    else:
        ids = build_id_list(file_maps, args.limit, args.select, args.seed)
        if not ids:
            raise SystemExit("各数据集 id 交集为空, 检查文件名是否一致")
        save_id_list(id_list_path, ids)
        log.info("生成 id 列表 %s: %d 个(来自 %s 的交集)", id_list_path, len(ids), names)

    if args.build_ids_only:
        log.info("--build-ids-only: id 列表已就绪, 退出")
        return

    if args.num_shards > 1:
        if not (0 <= args.shard < args.num_shards):
            raise SystemExit(f"--shard {args.shard} 必须在 [0, {args.num_shards}) 内")
        ids = ids[args.shard::args.num_shards]

    # ---- 只加载真正需要的模型 ----
    need_feats = set()
    for n in names:
        need_feats |= set(DATASETS[n][1])
    device = f"cuda:{args.gpu}"

    codec = None
    if "codes" in need_feats:
        log.info("加载 Mimi: %s (前 %d 层码本, %.1fHz)", mimi_dir, args.num_quantizers, CODEC_RATE)
        codec = MimiCodec(mimi_dir, device=device, num_quantizers=args.num_quantizers,
                          half=args.codec_fp16, chunk_s=args.chunk_s, warmup_s=args.warmup_s)

    extractor = None
    samoye_need = tuple(f for f in ("ppg", "vec", "f0") if f in need_feats)
    if samoye_need:
        log.info("加载 samoye 特征模型: %s", samoye_need)
        extractor = SamoyeExtractor(samoye, device=device, need=samoye_need)

    # ---- 主循环: 按 id 走, 一个 id 的三个数据集连着做完, 断点续跑以三元组为单位 ----
    total = len(ids) * len(names)
    done = skipped = failed = 0
    t_start = time.time()

    for k, sid in enumerate(ids):
        for n in names:
            sub, feats = DATASETS[n]
            out = cache / n / f"{sid}.npz"
            if args.skip_existing and out.exists():
                skipped += 1
                continue
            src = file_maps[n].get(sid)
            if src is None:
                skipped += 1
                continue
            try:
                arrays, meta = extract_one(src, feats, extractor, codec, args.grid, args.ffmpeg)
                meta.update(id=sid, dataset=n)
                save_npz(out, arrays, meta)
                done += 1
            except Exception:
                failed += 1
                log.warning("%s/%s 失败:\n%s", n, sid, traceback.format_exc())

        if (k + 1) % 10 == 0 or k + 1 == len(ids):
            el = time.time() - t_start
            rate = (k + 1) / el if el > 0 else 0
            eta = (len(ids) - k - 1) / rate if rate > 0 else 0
            log.info("[%d/%d ids] 完成 %d 跳过 %d 失败 %d | %.1f min 已用, ETA %.1f min",
                     k + 1, len(ids), done, skipped, failed, el / 60, eta / 60)

    size = sum(f.stat().st_size for n in names for f in (cache / n).glob("*.npz")) if names else 0
    log.info("结束: 完成 %d / 共 %d, 跳过 %d, 失败 %d, 缓存占用 %.1f GB",
             done, total, skipped, failed, size / 1e9)


if __name__ == "__main__":
    main()
