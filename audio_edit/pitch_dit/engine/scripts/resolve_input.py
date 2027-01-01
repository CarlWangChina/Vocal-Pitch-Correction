#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把任意输入音频归一成 48k 单声道 wav（selfcheck/预编码共用的前置）。"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main():
    src = Path(sys.argv[1])
    dst = src.with_suffix(".48k.wav")
    cmd = ["ffmpeg", "-y", "-i", str(src), "-ac", "1", "-ar", "48000",
           "-sample_fmt", "f32", str(dst)]
    subprocess.run(cmd, check=True, capture_output=True)
    print(dst)


if __name__ == "__main__":
    main()
