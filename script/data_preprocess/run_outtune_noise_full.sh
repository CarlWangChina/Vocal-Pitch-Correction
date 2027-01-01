#!/bin/bash
# 全量生成 audio_outtune_noise（跑调 + 随机噪声，23874 个）
# 低优先级（nice/ionice）以免干扰正在跑的训练；断点续跑友好（--skip-existing 默认开）。
set -u
cd /home/w-4090/projects/audio_edit/script/data_preprocess
P=/home/w-4090/miniconda3/envs/acestep/bin/python
OUT=/home/w-4090/projects/audio_edit/data/audio_outtune_noise
LOG=/home/w-4090/projects/audio_edit/data/audio_outtune_noise/generate_full.log
WORKERS=${WORKERS:-16}

mkdir -p "$OUT"
nohup nice -n 10 ionice -c2 -n7 "$P" audio_make_outtune_noise.py \
    --workers "$WORKERS" \
    --out-dir "$OUT" \
    --manifest "$OUT/snr_manifest.csv" \
    > "$LOG" 2>&1 < /dev/null &

sleep 3
echo "PID=$!"
echo "log: $LOG"
tail -5 "$LOG" 2>/dev/null
