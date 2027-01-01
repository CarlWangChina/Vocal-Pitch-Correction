#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""为 outtune_svc 抽参考音色片段: 每个新 id 配一个音色, 取 audio_ori_old 里随机另一首的
"中间随机 30 秒有声片段", 存成 16kHz 单声道 wav(spk encoder 的输入口径)。

为什么要单独截片段而不是直接用整首:
  SpkEncoderHelper -> AudioProcessor.load_wav(..., sr=16000) -> resample=True 会走
  librosa.load(整首 16k 重采样), 整首 240s @16k = 7.7MB float64, 每次要重采样 + 算 mel;
  而且用户明确要求"不要用整个音频来推理音色向量"。截 30s 后这部分成本与显存都降一个量级,
  且随机取"中间有声片段"避免拿到前奏/尾奏的静音。

音色池 = audio_ori_old(重组前的原始音频, 独立歌手/曲目), 与新的 audio_ori 不同源,
符合"换成另一个人的音色"。

按被测 id 的 hash 决定选谁 + 选哪段, 所以可复现、与并行顺序无关。
片段按"被选中源"命名并按内容去重: 多个新 id 撞到同一首时只截一次。

用法:
  python make_spk_clips.py --limit 20            # 测试
  python make_spk_clips.py --workers 32          # 全量
"""

import argparse
import logging
import os
import random
import struct
import subprocess
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

log = logging.getLogger("make_spk_clips")

AUDIO_EXTS = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac", ".wma"}
SR = 16000


def decode_mono16k(src, sr=SR):
    """ffmpeg 解码成单声道 float32 @sr(走管道, 不落盘)。"""
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(src), "-vn",
           "-ac", "1", "-ar", str(sr), "-f", "f32le", "-acodec", "pcm_f32le", "-"]
    r = subprocess.run(cmd, capture_output=True, stdin=subprocess.DEVNULL)
    if r.returncode != 0 or not r.stdout:
        raise RuntimeError(f"ffmpeg 解码失败: {r.stderr.decode(errors='replace')[-300:]}")
    return np.frombuffer(r.stdout, dtype=np.float32).copy()


def pick_voiced_window(y, sr, win_s=30.0, rng=None):
    """在音频中间区域随机挑一个 win_s 秒的"有声"窗口, 返回该段波形。

    做法: 25ms hop / 50ms 窗算 RMS -> 有声帧判定(rms > max(1e-4, 0.15*中位数)) ->
    在中间 [0.25, 0.75] 的起点范围内, 取有声帧占比 >= 0.8 的候选窗口, 随机选一个。
    没有达标候选就退化为"有声帧最多、最靠近中心"的那个。
    """
    rng = rng or random.Random(0)
    n = int(round(win_s * sr))
    N = y.shape[0]
    if N <= n:
        return y  # 太短, 整段用

    fl = int(0.05 * sr)
    hop = int(0.025 * sr)
    nf = 1 + (N - fl) // hop
    # 用 stride trick 算每帧 RMS
    idx = np.arange(fl)[None, :] + hop * np.arange(nf)[:, None]
    frames = y[idx]
    rms = np.sqrt((frames ** 2).mean(axis=1) + 1e-12)
    pos = rms[rms > 0]
    thr = max(1e-4, 0.15 * float(np.median(pos)) if pos.size else 1e-4)
    voiced = rms > thr

    wf = max(1, int(round(win_s * sr / hop)))          # 窗口含多少帧
    lo = int(0.25 * (nf - wf))
    hi = max(lo, int(0.75 * (nf - wf)))
    starts = np.arange(lo, hi + 1)
    if starts.size == 0:
        starts = np.array([max(0, (nf - wf) // 2)])
    # 用累积和算窗口内有声帧占比(逐窗切片是 O(n*wf), 候选上万时会明显拖慢)
    cs = np.concatenate([[0], np.cumsum(voiced.astype(np.int64))])
    cnt = cs[np.minimum(starts + wf, nf)] - cs[starts]
    frac = cnt / float(wf)
    ok = np.where(frac >= 0.8)[0]
    if ok.size:
        pick = int(rng.choice(ok))
    else:
        center = (nf - wf) / 2.0
        score = frac - 1e-3 * np.abs(starts - center)
        pick = int(np.argmax(score))
    s0 = starts[pick] * hop
    return y[s0:s0 + n]


def write_wav16k(path, y):
    """写 16-bit PCM 单声道 wav(不引 soundfile, 避免多进程导入开销)。"""
    pcm = np.clip(y, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype(np.int16)
    n = pcm.shape[0]
    with open(path, "wb") as f:
        f.write(b"RIFF")
        f.write(struct.pack("<I", 36 + n * 2))
        f.write(b"WAVEfmt ")
        f.write(struct.pack("<IHHIIHH", 16, 1, 1, SR, SR * 2, 2, 16))
        f.write(b"data")
        f.write(struct.pack("<I", n * 2))
        f.write(pcm.tobytes())


def ref_seed(sid):
    import hashlib
    return int.from_bytes(hashlib.sha1(sid.encode()).digest()[:8], "big")


def _worker(task):
    """返回 (被测id, 参考来源stem, 状态)。"""
    sid, ref_path, out_path, win_s = task
    try:
        if os.path.exists(out_path) and os.path.getsize(out_path) > 44:
            return (sid, Path(ref_path).stem, "cached")
        y = decode_mono16k(ref_path)
        rng = random.Random(ref_seed(sid))
        seg = pick_voiced_window(y, SR, win_s, rng)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        write_wav16k(out_path, seg)
        return (sid, Path(ref_path).stem, "ok")
    except Exception:
        return (sid, Path(ref_path).stem, "FAIL " + traceback.format_exc()[-200:])


def main():
    ap = argparse.ArgumentParser(description="抽 outtune_svc 的参考音色片段")
    ap.add_argument("--ids", default="/mnt/nvme1n1/audio_edit/cache/ids.txt")
    ap.add_argument("--ref-dir", default="/mnt/nvme0n1p1/audio_edit/data/audio_ori_old")
    ap.add_argument("--out-dir", default="/mnt/nvme0n1p1/audio_edit/data/spk16k")
    ap.add_argument("--map-out", default="/mnt/nvme0n1p1/audio_edit/data/outtune_svc_spk_map.tsv")
    ap.add_argument("--win-sec", type=float, default=30.0)
    ap.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 8))
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")

    ids = [l.strip() for l in open(args.ids, encoding="utf-8") if l.strip()]
    pool = sorted(p for p in Path(args.ref_dir).iterdir()
                  if p.is_file() and p.suffix.lower() in AUDIO_EXTS)
    if not pool:
        raise SystemExit(f"{args.ref_dir} 下没有音频")
    log.info("待配音色的 id %d 个; 音色池 %d 首 (来自 %s)", len(ids), len(pool), args.ref_dir)
    if args.limit:
        ids = ids[: args.limit]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Path(args.map_out).parent.mkdir(parents=True, exist_ok=True)
    # 每个 id 选一个参考(排除同 id), 由 id 的 hash 决定 -> 可复现
    # 注意: 不要对每个 id 建一遍候选列表(pool 有 2.4 万条, ids 2.1 万 -> 5 亿次迭代,
    # 实测卡在这上面出不来)。按索引取, 撞到自身就重摇(概率 ~1/24000)。
    pool_stems = [p.stem for p in pool]
    n_pool = len(pool)
    tasks, mapping = [], []
    for sid in ids:
        rng = random.Random(ref_seed(sid))
        j = rng.randrange(n_pool)
        while pool_stems[j] == sid:
            j = rng.randrange(n_pool)
        ref = pool[j]
        mapping.append((sid, ref.stem))
        tasks.append((sid, str(ref), str(out_dir / f"{ref.stem}.wav"), args.win_sec))

    # 同一参考只截一次: 去重(保留第一条映射即可, 输出名一样)
    seen, uniq = set(), []
    for t in tasks:
        key = t[2]
        if key in seen:
            continue
        seen.add(key)
        uniq.append(t)
    log.info("需要截取的唯一片段 %d 个(去重前 %d)", len(uniq), len(tasks))

    Path(args.map_out).write_text(
        "# 被测id\t参考音色来源(音频在 audio_ori_old 里的文件名 stem)\t片段\n"
        + "".join(f"{a}\t{b}\t{b}.wav\n" for a, b in mapping), encoding="utf-8")
    log.info("映射写入 %s", args.map_out)

    ok = cached = 0
    fails = []
    if args.workers <= 1:
        for t in uniq:
            sid, stem, st = _worker(t)
            ok += st == "ok"
            cached += st == "cached"
            if st.startswith("FAIL"):
                fails.append((sid, stem, st))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool_:
            futs = [pool_.submit(_worker, t) for t in uniq]
            for i, fut in enumerate(as_completed(futs), 1):
                sid, stem, st = fut.result()
                ok += st == "ok"
                cached += st == "cached"
                if st.startswith("FAIL"):
                    fails.append((sid, stem, st))
                if i % 500 == 0:
                    log.info("[%d/%d] ok=%d cached=%d fail=%d", i, len(uniq), ok, cached, len(fails))

    log.info("完成: 新截 %d, 已存在 %d, 失败 %d", ok, cached, len(fails))
    for sid, stem, st in fails[:5]:
        log.warning("%s -> %s: %s", sid, stem, st)
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
