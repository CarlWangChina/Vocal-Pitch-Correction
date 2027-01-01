#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 audio_ori_ext 里的音频按**内容 md5** 在 audio_ori 建文件(硬链接)。

与 md5_convert.py 的区别 / 为什么要单独一份:
  - md5_convert.py 会 **ffmpeg 重编码** 成 AAC 192k 再取 md5。当时源的采样率/容器杂,
    统一口径有必要。但 px32k 已经是 m4a/AAC 32k 单声道, 重编码只会:
      ① 白烧 870k 次 CPU; ② 体积从 57G 涨到 ~121G —— 而 audio_ori 所在盘
         (/mnt/nvme0n1p1) 只剩 107G, 直接写爆。
    所以这里**原样入库**, 文件名 = 文件字节内容的 md5(内容寻址语义不变)。
  - 用 **硬链接**(os.link) 而不是 copy: audio_ori 与 audio_ori_ext 在同一个
     文件系统上(实测 dev 相同), 硬链接不占额外空间、不占新 inode。
     副作用(需知情): ① 事后删 audio_ori_ext **不会**释放这些文件的空间;
     ② 同一 inode 两处可见, 谁改了内容两边都变 —— 本语料只读, 无风险。
     跨设备时自动回退成 copy。

命名/去重:
  - 目标已存在同名文件 -> 跳过(内容寻址天然去重; 顺便校验字节 md5 一致)。
  - 记录 manifest(md5 -> 源相对路径), **追加**到独立的 audio_ori_ext_manifest.tsv,
    不动历史的 audio_ori_manifest.tsv(md5_convert.py 的产物)。

用法:
  python hash_link_ori.py --limit 100            # 试跑
  python hash_link_ori.py --workers 16           # 全量
  python hash_link_ori.py --verify --sample 500  # 抽查 文件名==内容md5
"""

import argparse
import hashlib
import logging
import os
import shutil
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

log = logging.getLogger("hash_link_ori")

AUDIO_EXTS = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac", ".wma"}


def file_md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def link_one(task):
    """源 -> audio_ori/<md5><ext>。返回 (md5, rel, note)。"""
    src, rel, out_dir = task
    try:
        digest = file_md5(src)
        ext = os.path.splitext(src)[1].lower()
        dst = os.path.join(out_dir, f"{digest}{ext}")
        if os.path.exists(dst):
            # 已存在: 校验真的是同一份内容, 不是撞名
            if os.path.getsize(dst) == os.path.getsize(src) and file_md5(dst) == digest:
                return (digest, rel, "dup")
            return (None, rel, f"目标已存在但内容不符: {dst}")
        try:
            os.link(src, dst)          # 同 fs: 零成本
        except OSError:
            shutil.copyfile(src, dst)  # 跨 fs 回退
        return (digest, rel, "ok")
    except Exception:
        return (None, rel, traceback.format_exc()[-300:])


def _worker(task):
    return link_one(task)


def collect(src_dir, subdir=None):
    """收集源音频。subdir 非空时只取该子树(相对 src_dir)。"""
    base = Path(src_dir)
    root = base / subdir if subdir else base
    out = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
            out.append((str(p), str(p.relative_to(base))))
    return out


def main():
    ap = argparse.ArgumentParser(description="audio_ori_ext -> audio_ori (md5 硬链接)")
    ap.add_argument("--src-dir", default=str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/data/audio_ori_ext")
    ap.add_argument("--out-dir", default=str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/data/audio_ori")
    ap.add_argument("--manifest", default=None,
                    help="md5->源路径映射 (默认 <out_dir>/../audio_ori_ext_manifest.tsv)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--subdir", default=None,
                    help="只处理 src-dir 下的这个子树, 如 px32k")
    ap.add_argument("--revert", action="store_true",
                    help="回滚: 删掉本次在 out-dir 建立的链接(只删 nlink==2 的硬链接, 绝不动真实文件)")
    ap.add_argument("--verify", action="store_true", help="只校验 out-dir 文件名==内容md5")
    ap.add_argument("--sample", type=int, default=500, help="--verify 抽查数量(0=全量)")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    out_dir = Path(args.out_dir)

    if args.revert:
        # 只删"硬链接"(nlink>=2)且 md5 与文件名一致的文件 —— 绝不误删真实文件。
        man = Path(args.manifest) if args.manifest else out_dir.parent / "audio_ori_ext_manifest.tsv"
        if not man.exists():
            log.error("没有 manifest, 不敢回滚: %s", man)
            return 1
        md5s = set()
        for line in man.read_text(encoding="utf-8").splitlines():
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) >= 1 and parts[0]:
                md5s.add(parts[0])
        log.info("manifest 记录 %d 个 md5, 开始回滚", len(md5s))
        n_rm = n_skip = n_miss = 0
        for md5 in sorted(md5s):
            for p in out_dir.glob(f"{md5}.*"):
                if not p.is_file():
                    continue
                st = p.stat()
                if st.st_nlink >= 2 and file_md5(p) == md5:
                    p.unlink()
                    n_rm += 1
                else:
                    log.warning("跳过(非硬链接或 md5 不符): %s", p.name)
                    n_skip += 1
        log.info("回滚完成: 删除 %d, 跳过 %d, 未找到 %d", n_rm, n_skip, n_miss)
        return 0 if n_skip == 0 else 1

    if args.verify:
        files = sorted(out_dir.glob("*"))
        files = [f for f in files if f.is_file()]
        if args.sample and args.sample < len(files):
            import random
            random.seed(4242)
            files = random.sample(files, args.sample)
        bad = 0
        t0 = time.time()
        for p in files:
            if file_md5(p) != p.stem:
                bad += 1
                log.warning("md5 不符: %s", p.name)
        log.info("校验: %d 个文件, %d 个不符 (%.1fs)", len(files), bad, time.time() - t0)
        return 0 if bad == 0 else 1

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = Path(args.manifest) if args.manifest else out_dir.parent / "audio_ori_ext_manifest.tsv"
    srcs = collect(args.src_dir, args.subdir)
    if args.limit:
        srcs = srcs[: args.limit]
    log.info("源文件 %d 个 (来自 %s)", len(srcs), args.src_dir)
    log.info("输出 -> %s | manifest -> %s | workers=%d", out_dir, manifest, args.workers)

    tasks = [(s, r, str(out_dir)) for s, r in srcs]
    t0 = time.time()
    rows, fails = [], []
    n_ok = n_dup = 0

    mode = "a" if manifest.exists() else "w"
    with open(manifest, mode, encoding="utf-8") as mf:
        if mode == "w":
            mf.write("# md5\t源相对路径\t说明\n")
        if args.workers <= 1:
            it = (_worker(t) for t in tasks)
            for i, res in enumerate(it, 1):
                _acc(res, rows, fails, mf)
                md5, _, note = res
                n_ok += note == "ok"
                n_dup += note == "dup"
                if i % 20000 == 0:
                    log.info("[%d/%d] ok=%d dup=%d fail=%d | %.0f/s", i, len(tasks), n_ok, n_dup,
                             len(fails), i / max(time.time() - t0, 1e-6))
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                futs = [pool.submit(_worker, t) for t in tasks]
                for i, fut in enumerate(as_completed(futs), 1):
                    res = fut.result()
                    _acc(res, rows, fails, mf)
                    md5, _, note = res
                    n_ok += note == "ok"
                    n_dup += note == "dup"
                    if i % 20000 == 0:
                        mf.flush()
                        log.info("[%d/%d] ok=%d dup=%d fail=%d | %.0f/s", i, len(tasks), n_ok,
                                 n_dup, len(fails), i / max(time.time() - t0, 1e-6))

    if fails:
        with open(str(manifest) + ".failed", "w", encoding="utf-8") as f:
            for rel, note in fails:
                f.write(f"{rel}\t{note}\n")

    dt = time.time() - t0
    log.info("完成: 源 %d, 新建 %d, 已存在 %d, 失败 %d, 唯一 md5 %d | %.1f min",
             len(srcs), n_ok, n_dup, len(fails), len({r[0] for r in rows}), dt / 60)
    return 1 if fails else 0


def _acc(res, rows, fails, mf):
    md5, rel, note = res
    if md5:
        rows.append((md5, rel, note))
        mf.write(f"{md5}\t{rel}\t{note}\n")
    else:
        fails.append((rel, note))


if __name__ == "__main__":
    sys.exit(main())
