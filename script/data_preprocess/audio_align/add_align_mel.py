#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""给 timeshift/outtune 缓存补抽逐帧频谱包络 log-mel(16kHz, 100 维 @100Hz)。

模型输入新增逐帧频谱包络(见 audio_align_ace/dataset.py build_feature), 拼在
[ppg, vec, f0, pd] 之后, feat_dim 1538 -> 1638。ori 的 mel 是 32kHz 历史遗留,
与这里无关; 这里只给 ts/ot 抽 16kHz 版作输入特征。

mel 规格: n_mels=100, n_fft=1024, hop 160 @16kHz(=100Hz), power_to_db, fmax=8kHz。
与 f0/pd 同为 100Hz, dataset 里按 R_MEL=4 池到 25Hz 模型网格。

用法(多进程, CPU 密集):
    python add_align_mel.py --datasets timeshift,outtune --shard $i --num-shards $N
断点续跑: npz 里已有 "mel" 就跳过。
"""
import os
import sys

_THREADS = os.environ.get("ALIGN_NUM_THREADS", "4")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, _THREADS)

import argparse  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import librosa  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from preprocess_align import decode_audio, load_id_list, save_npz  # noqa: E402

DEFAULT_ROOT = Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))
N_MELS = 100
HOP = 160
N_FFT = 1024
SR = 16000
DATASETS = ("timeshift", "outtune", "outtune_svc", "outtune_noise", "timeshift_svc")
# 默认只处理这两路(与历史行为一致); outtune_noise 必须 --datasets 显式点名。
DEFAULT_DATASETS = ("timeshift_svc", "outtune")


def extract_mel(wav, sr=SR, n_mels=N_MELS, hop=HOP, n_fft=N_FFT):
    S = librosa.feature.melspectrogram(y=wav, sr=sr, n_fft=n_fft, hop_length=hop,
                                       n_mels=n_mels, fmin=0.0, fmax=sr // 2)
    return librosa.power_to_db(S, ref=1.0).T.astype(np.float32)   # (T, n_mels) @100Hz


def pool_mel_model_grid(mel, model_rate=25.0):
    """把 (T, 100) @100Hz 的 mel 均值池化到 25Hz(向下取整), 与 dataset._pool(mel,4,n)
    语义严格一致(取前 4n 行); 尾部不足 4 帧的部分训练端本就读不到, 丢弃等价。"""
    r = int(round(100.0 / model_rate))     # 4
    n = mel.shape[0] // r
    return mel[: n * r].reshape(n, r, mel.shape[1]).mean(axis=1)


def read_meta(z) -> dict:
    m = z["meta"]
    s = m.item() if getattr(m, "ndim", 1) == 0 else str(m)
    return json.loads(s)


def main():
    p = argparse.ArgumentParser(description="ts/ot 缓存补抽 log-mel 频谱包络")
    p.add_argument("--root", default=str(DEFAULT_ROOT))
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--datasets", default=",".join(DEFAULT_DATASETS))
    p.add_argument("--id-list", default=None, help="默认 <cache>/ids_complete.txt")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--ffmpeg", default="ffmpeg")
    p.add_argument("--mel-dtype", default="float32", choices=["float32", "float16"],
                   help="mel 落盘 dtype。整曲缓存空间紧张时用 float16(dB 值量化误差 ~0.03dB, "
                        "dataset 读入后照样 .astype(float32), 体积减半)")
    p.add_argument("--grid", default="native", choices=["native", "model25"],
                   help="model25 = mel 池化到 25Hz 模型网格后落盘(ext 短句省体积模式, "
                        "与 dataset._pool(mel,4,n) 读取语义严格等价; 需与 "
                        "preprocess_align --grid model25 搭配)")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    log = logging.getLogger("add_align_mel")
    for noisy in ("numba", "numba.core", "librosa", "matplotlib", "urllib3", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    root = Path(args.root)
    cache = Path(args.cache_dir) if args.cache_dir else root / "data" / "cache"
    id_list_path = Path(args.id_list) if args.id_list else cache / "ids_complete.txt"
    ids = load_id_list(id_list_path)
    names = [x.strip() for x in args.datasets.split(",") if x.strip()]
    unknown = [n for n in names if n not in DATASETS]
    if unknown:
        raise SystemExit(f"未知数据集: {unknown}, 可选 {DATASETS}")

    if args.num_shards > 1:
        ids = ids[args.shard::args.num_shards]
    log.info("shard %d/%d: %d ids x %s, dry-run=%s",
             args.shard, args.num_shards, len(ids), names, args.dry_run)

    done = skipped = failed = 0
    t0 = time.time()
    for k, sid in enumerate(ids):
        for n in names:
            npz_path = cache / n / f"{sid}.npz"
            if not npz_path.exists():
                skipped += 1
                continue
            try:
                with np.load(npz_path, allow_pickle=False) as z:
                    if "mel" in z.files and z["mel"].shape[-1] == N_MELS:
                        skipped += 1
                        continue
                    meta = read_meta(z)
                    arrays = {key: z[key] for key in z.files if key != "meta"}
                    src = meta["src"]
                if not os.path.exists(src):
                    failed += 1
                    log.warning("源音频缺失 %s/%s: %s", n, sid, src)
                    continue
                if args.dry_run:
                    done += 1
                    continue
                wav = decode_audio(src, SR, args.ffmpeg)
                mel = extract_mel(wav)
                if args.grid == "model25":
                    mel = pool_mel_model_grid(mel)
                if args.mel_dtype == "float16":
                    mel = mel.astype(np.float16)
                arrays["mel"] = mel
                meta["mel_rate"] = 25.0 if args.grid == "model25" else 100.0
                save_npz(npz_path, arrays, meta)
                done += 1
            except Exception:
                failed += 1
                log.warning("%s/%s 失败:\n%s", n, sid, traceback.format_exc())

        if (k + 1) % 20 == 0 or k + 1 == len(ids):
            el = time.time() - t0
            rate = (k + 1) * len(names) / el if el else 0
            eta = (len(ids) - k - 1) * len(names) / rate if rate else 0
            log.info("[%d/%d ids] 加 mel %d 跳过 %d 失败 %d | 用时 %.1f min ETA %.1f min",
                     k + 1, len(ids), done, skipped, failed, el / 60, eta / 60)

    log.info("结束: 加 mel %d, 跳过 %d, 失败 %d", done, skipped, failed)


if __name__ == "__main__":
    main()
