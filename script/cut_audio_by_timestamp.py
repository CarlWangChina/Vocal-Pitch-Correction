#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按歌词时间戳从音频截取片段（独立工具，不依赖训练脚本）。

从一个带时间戳的 .ksc 歌词文件（``karaoke.add('MM:SS.mmm','MM:SS.mmm','[字][字]...','dur')``）
读取每一行的起止时间，用 ffmpeg 把对应片段从音频里截出来，每个片段一个文件。

用法：

    python cut_audio_by_timestamp.py \
        --audio data/audio_ori/0001.mp3 \
        --lyric data/lyric/0001.ksc \
        --out cuts/0001/

输出文件名：``{prefix}_{index:04d}_{start:.2f}-{end:.2f}.{fmt}``
  ``prefix`` 默认取音频文件名 stem（可 ``--prefix`` 覆盖），``index`` 为片段序号。
  每个片段同时写进 ``manifest.json``（片段 -> 起止时间 + 歌词 + 文件名）。

选项：

    --audio PATH         待截取的音频（任意 ffmpeg 可解码格式：mp3 / m4a(AAC) / flac / wav）
    --lyric PATH         带时间戳的 .ksc 歌词文件
    --out DIR            输出目录
    --format {wav,flac,mp3}  输出编码（默认 wav，pcm_s16le 无损，便于后续 VAE 编码）
    --sr RATE            输出采样率（默认 48000，与 VAE 管线 TARGET_SR 一致）
    --channels N         输出声道数（默认 2）
    --min-seconds FLOAT  跳过短于此秒数的片段（默认 1.0）
    --skip-instrumental  跳过间奏 [MM] 行
    --prefix NAME        输出文件前缀（默认取音频文件名 stem）
    --no-manifest        不写 manifest.json
    --dry-run            只打印将截取的片段，不真正调用 ffmpeg

说明：
  - 截取用 ``ffmpeg -i <audio> -ss <start> -t <dur>``（输出端 seek），是采样级精确的；
    代价是每个片段都要从头解码一次。对一首几分钟的歌 + 几十个片段足够快。
  - 时间戳解析与 fine_tune 的 ``parse_ksc`` 保持一致（支持 'MM:SS.mmm' 与 'H:MM:SS.mmm'）。
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

_KSC_RE = re.compile(r"karaoke\.add\(\s*'([^']+)'\s*,\s*'([^']+)'\s*,\s*'([^']*)'")

_CODEC = {"wav": "pcm_s16le", "flac": "flac", "mp3": "libmp3lame"}


def _parse_time(t: str) -> float:
    """'MM:SS.mmm' 或 'H:MM:SS.mmm' -> 秒。"""
    parts = t.strip().split(":")
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    return 0.0


def parse_ksc(text: str) -> List[Tuple[float, float, str]]:
    """返回 [(start_sec, end_sec, lyric_text), ...]，跳过无法解析的行。"""
    segments: List[Tuple[float, float, str]] = []
    for line in text.splitlines():
        m = _KSC_RE.search(line)
        if not m:
            continue
        start, end, raw = m.group(1), m.group(2), m.group(3)
        lyric = "".join(re.findall(r"\[([^\]]*)\]", raw))
        segments.append((_parse_time(start), _parse_time(end), lyric))
    return segments


def _cut_segment(audio: str, start: float, dur: float, out: str, fmt: str, sr: int, channels: int) -> None:
    """用 ffmpeg 截取 [start, start+dur] 到 out（采样级精确：-ss 放在 -i 之后）。"""
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-i", audio,
        "-ss", f"{start:.3f}",
        "-t", f"{dur:.3f}",
        "-map", "0:a:0",
        "-ac", str(channels),
        "-ar", str(sr),
        "-c:a", _CODEC[fmt],
    ]
    if fmt == "mp3":
        cmd += ["-q:a", "2"]
    cmd.append(out)

    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg 截取失败 [{start:.2f}s,{dur:.2f}s]: "
                           f"{proc.stderr.decode(errors='replace')[:300]}")


def main() -> int:
    p = argparse.ArgumentParser(description="按歌词时间戳从音频截取片段")
    p.add_argument("--audio", required=True, help="待截取的音频文件")
    p.add_argument("--lyric", required=True, help="带时间戳的 .ksc 歌词文件")
    p.add_argument("--out", required=True, help="输出目录")
    p.add_argument("--format", default="wav", choices=list(_CODEC), help="输出编码（默认 wav）")
    p.add_argument("--sr", type=int, default=48000, help="输出采样率（默认 48000）")
    p.add_argument("--channels", type=int, default=2, help="输出声道数（默认 2）")
    p.add_argument("--min-seconds", type=float, default=1.0, help="跳过短于此秒数的片段")
    p.add_argument("--skip-instrumental", action="store_true", help="跳过间奏 [MM] 行")
    p.add_argument("--prefix", default=None, help="输出文件前缀（默认取音频 stem）")
    p.add_argument("--no-manifest", action="store_true", help="不写 manifest.json")
    p.add_argument("--dry-run", action="store_true", help="只打印，不截取")
    args = p.parse_args()

    if shutil.which("ffmpeg") is None:
        print("错误：找不到 ffmpeg，请确认它已安装并在 PATH 里", file=sys.stderr)
        return 1

    audio_path = Path(args.audio)
    lyric_path = Path(args.lyric)
    if not audio_path.is_file():
        print(f"错误：音频文件不存在 {audio_path}", file=sys.stderr)
        return 1
    if not lyric_path.is_file():
        print(f"错误：歌词文件不存在 {lyric_path}", file=sys.stderr)
        return 1

    segments = parse_ksc(lyric_path.read_text(encoding="utf-8", errors="replace"))
    if not segments:
        print(f"错误：歌词文件里没有可解析的片段 {lyric_path}", file=sys.stderr)
        return 1

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.prefix or audio_path.stem

    manifest: List[dict] = []
    written = 0
    skipped = 0

    for idx, (start_s, end_s, lyric_text) in enumerate(segments):
        dur = end_s - start_s
        if dur <= 0:
            skipped += 1
            continue
        if args.skip_instrumental and (not lyric_text or lyric_text.strip().upper() == "MM"):
            skipped += 1
            continue
        if dur < args.min_seconds:
            skipped += 1
            continue

        out_name = f"{prefix}_{idx:04d}_{start_s:.2f}-{end_s:.2f}.{args.format}"
        out_path = out_dir / out_name

        entry = {
            "index": idx,
            "start": round(start_s, 3),
            "end": round(end_s, 3),
            "duration": round(dur, 3),
            "lyric": lyric_text,
            "file": out_name,
        }

        if args.dry_run:
            print(f"[dry-run] {out_name}  {start_s:.2f}-{end_s:.2f}s  {lyric_text[:20]}")
        else:
            try:
                _cut_segment(str(audio_path), start_s, dur, str(out_path), args.format, args.sr, args.channels)
            except RuntimeError as e:
                print(f"错误：{e}", file=sys.stderr)
                return 1
            print(f"[{idx:04d}] {out_name}  {start_s:.2f}-{end_s:.2f}s  {lyric_text[:20]}")

        manifest.append(entry)
        written += 1

    if not args.dry_run and not args.no_manifest:
        (out_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    print(f"\n完成：截取 {written} 段，跳过 {skipped} 段，输出目录 {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
