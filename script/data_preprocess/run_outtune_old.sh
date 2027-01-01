#!/usr/bin/env bash
# old 语料: 跑 outtune(audio_ori_old + audio_f0 -> audio_outtune)。
# outtune 是 CPU 密集(pyworld/rubberband/ffmpeg), 不用 GPU, 8 分片按 CPU worker 分。
# 用法: nohup bash run_outtune_old.sh > /tmp/outtune_old_main.log 2>&1 < /dev/null &
set -uo pipefail
cd /home/w-4090/projects/audio_edit
source /home/w-4090/miniconda3/etc/profile.d/conda.sh
conda activate audio_edit

D=/mnt/nvme0n1p1/audio_edit/data
log() { echo "[$(date +%F\ %H:%M:%S)] $*"; }
N=8

log "start outtune old: ori=audio_ori_old f0=audio_f0 -> audio_outtune"
PIDS=()
for i in $(seq 0 $((N - 1))); do
  nohup python -u script/data_preprocess/audio_make_outtune.py \
    --ori-dir "$D/audio_ori_old" --f0-dir "$D/audio_f0" --out-dir "$D/audio_outtune" \
    --shard $i --num-shards $N --workers 6 \
    > /tmp/outtune_old_$i.log 2>&1 < /dev/null &
  PIDS+=($!)
done
log "pids=${PIDS[*]}"
for p in "${PIDS[@]}"; do wait "$p" || log "pid=$p nonzero"; done
log "outtune old done: $(ls $D/audio_outtune | wc -l) files"
for i in $(seq 0 $((N - 1))); do
  printf "  shard%s: %s\n" $i "$(grep -oE '结束[^|]*|完成 [0-9]+' /tmp/outtune_old_$i.log | tail -1)"
done
