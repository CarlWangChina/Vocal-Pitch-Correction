#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 audio_ori_ext 里所有音频拍平 + 转 m4a, 文件名 = m4a 内容的 md5。

目的(用户原话): "把目录的层次结构展开" —— audio_ori_ext 是 m4singer/歌手#歌名/0001.wav 这种
深层结构, 且 basename 会撞(实测 58 个重名), 所以用内容 md5 当主键: 同一个 id 在整个管线里
唯一, 且内容相同天然去重。

要点:
  - **md5 必须是对产出的 m4a 字节做**(不是源文件), 用户明确要求 "文件名使用m4a文件内容的md5"。
    实测 ffmpeg 的 AAC 编码对同一输入是确定性的(重跑 5 次 md5 全同), 所以这个主键稳定。
  - 拍平会丢掉"谁是谁"的信息 → 同时写 manifest.tsv(md5 -> 源相对路径 + 时长), 事后可回溯。
    没有这个文件, 音色溯源/重跑都没法做。
  - 内容撞车(两个源产出同一 m4a)只保留一份, 但两条源都记进 manifest, 数量对不上时能查。
  - 原子落地: 先写 out_dir/.tmp.xxx 再 os.replace, 并行下两个 worker 撞同一 md5 也安全。

用法:
  python md5_convert.py --limit 20                  # 测试
  python md5_convert.py --workers 48                # 全量
  python md5_convert.py --verify                    # 只校验(文件名==内容md5)
"""

import argparse
import hashlib
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

log = logging.getLogger("md5_convert")

AUDIO_EXTS = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac", ".wma"}


def file_md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def probe_duration(path, ffprobe="ffprobe"):
    """时长(秒), 拿不到返回 0。"""
    try:
        out = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=60)
        return float(out.stdout.strip())
    except Exception:
        return 0.0


def convert_one(task, ffmpeg, out_dir, cbr):
    """把源文件转 m4a -> 按内容 md5 命名落地。返回 (md5, 源相对路径, 源时长, 输出时长, 说明)。"""
    src, rel = task
    tmp = os.path.join(out_dir, f".tmp.{os.getpid()}.{int(time.time() * 1000) % 1000000}.m4a")
    try:
        cmd = [ffmpeg, "-nostdin", "-y", "-v", "error", "-i", str(src), "-vn",
               "-c:a", "aac", "-b:a", cbr, tmp]
        r = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL,
                           encoding="utf-8", errors="replace")
        if r.returncode != 0 or not os.path.exists(tmp):
            return (None, rel, 0.0, 0.0, f"ffmpeg 失败: {(r.stderr or '')[-300:]}")
        digest = file_md5(tmp)
        dst = os.path.join(out_dir, f"{digest}.m4a")
        if os.path.exists(dst):
            # 内容撞车(或断点续跑): 字节相同才有意义, 校验一下
            os.remove(tmp)
            if file_md5(dst) != digest:
                return (None, rel, 0.0, 0.0, "目标已存在但 md5 不符(!)")
            return (digest, rel, 0.0, 0.0, "dup")
        os.replace(tmp, dst)  # 原子
        return (digest, rel, probe_duration(src), probe_duration(dst), "ok")
    except Exception:
        return (None, rel, 0.0, 0.0, traceback.format_exc()[-300:])
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def _worker(task):
    src, rel, ffmpeg, out_dir, cbr = task
    return convert_one((src, rel), ffmpeg, out_dir, cbr)


def collect(src_dir):
    out = []
    for p in sorted(Path(src_dir).rglob("*")):
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
            out.append((str(p), str(p.relative_to(src_dir))))
    return out


def main():
    ap = argparse.ArgumentParser(description="拍平 + 转 m4a (md5 命名)")
    ap.add_argument("--src-dir", default=str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/data/audio_ori_ext")
    ap.add_argument("--out-dir", default=str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/data/audio_ori")
    ap.add_argument("--manifest", default=None,
                    help="md5->源路径 映射 (默认 <out-dir>/../audio_ori_manifest.tsv)")
    ap.add_argument("--workers", type=int, default=min(48, (os.cpu_count() or 8)))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--cbr", default="192k", help="AAC 码率(与现有 audio_ori 一致)")
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--ffprobe", default="ffprobe")
    ap.add_argument("--verify", action="store_true", help="只校验 out-dir 里文件名==内容md5")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    out_dir = Path(args.out_dir)

    if args.verify:
        files = sorted(out_dir.glob("*.m4a"))
        bad = 0
        for i, p in enumerate(files):
            if file_md5(p) != p.stem:
                bad += 1
                log.warning("md5 不符: %s", p.name)
        log.info("校验完成: %d 个文件, %d 个不符", len(files), bad)
        return 0 if bad == 0 else 1

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = Path(args.manifest) if args.manifest else out_dir.parent / "audio_ori_manifest.tsv"
    srcs = collect(args.src_dir)
    if args.limit:
        srcs = srcs[: args.limit]
    log.info("源文件 %d 个 (来自 %s)", len(srcs), args.src_dir)
    log.info("输出 -> %s, manifest -> %s, workers=%d", out_dir, manifest, args.workers)

    tasks = [(s, r, args.ffmpeg, str(out_dir), args.cbr) for s, r in srcs]
    t0 = time.time()
    rows, fails = [], []
    n_ok = n_dup = 0

    if args.workers <= 1:
        it = (_worker(t) for t in tasks)
        for i, res in enumerate(it, 1):
            md5, rel, sd, od, note = res
            _acc(res, rows, fails)
            if md5:
                n_ok += note == "ok"
                n_dup += note == "dup"
            if i % 200 == 0:
                log.info("[%d/%d] ok=%d dup=%d fail=%d | %.1f/s", i, len(tasks), n_ok, n_dup,
                         len(fails), i / max(time.time() - t0, 1e-6))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_worker, t) for t in tasks]
            for i, fut in enumerate(as_completed(futs), 1):
                md5, rel, sd, od, note = fut.result()
                if md5:
                    rows.append((md5, rel, sd, od))
                    n_ok += note == "ok"
                    n_dup += note == "dup"
                else:
                    fails.append((rel, note))
                if i % 200 == 0:
                    log.info("[%d/%d] ok=%d dup=%d fail=%d | %.1f/s", i, len(tasks), n_ok, n_dup,
                             len(fails), i / max(time.time() - t0, 1e-6))

    # manifest: md5 去重(内容相同的源合并成一行, 用 ; 分隔)
    by_md5 = {}
    for md5, rel, sd, od in rows:
        e = by_md5.setdefault(md5, {"srcs": [], "sd": sd, "dur": od or sd})
        e["srcs"].append(rel)
    with open(manifest, "w", encoding="utf-8") as f:
        f.write("# md5\t源相对路径(多个用 ; 分隔)\t源时长s\tm4a时长s\n")
        for md5, e in sorted(by_md5.items()):
            f.write(f"{md5}\t{';'.join(e['srcs'])}\t{e['sd']:.3f}\t{e['dur']:.3f}\n")
    if fails:
        with open(str(manifest) + ".failed", "w", encoding="utf-8") as f:
            for rel, note in fails:
                f.write(f"{rel}\t{note}\n")

    dt = time.time() - t0
    log.info("完成: 源 %d, 新生成 %d, 内容重复 %d, 失败 %d, 唯一 md5 %d | %.1f min",
             len(srcs), n_ok, n_dup, len(fails), len(by_md5), dt / 60)
    if fails:
        log.warning("有失败, 见 %s.failed", manifest)
        return 1
    return 0


def _acc(res, rows, fails):
    md5, rel, sd, od, note = res
    if md5:
        rows.append((md5, rel, sd, od))
    else:
        fails.append((rel, note))


if __name__ == "__main__":
    sys.exit(main())
