#!/usr/bin/env bash
# old 语料: 生成 audio_timeshift_svc(内容源 = audio_timeshift, 音色换成 spk16k 片段)。
# 多卡: 默认 14 分片(GPU 1..7 各 2 进程)。--num-shards 与启动的分片数一致;
# 分片是 files[shard::N] 的独立切片, 所以随后补起剩余分片也是安全的(skip-existing)。
# 用法: nohup bash run_ts_svc_old.sh > /tmp/tssvc_main.log 2>&1 < /dev/null &
set -uo pipefail
cd /home/w-4090/projects/audio_edit
source /home/w-4090/miniconda3/etc/profile.d/conda.sh
conda activate audio_edit

D=/mnt/nvme0n1p1/audio_edit/data
C=/mnt/nvme1n1/audio_edit/cache
NS=${NS:-14}
FIRST=${FIRST:-0}
GPUS=(1 2 3 4 5 6 7)
NG=${#GPUS[@]}
log() { echo "[$(date +%F\ %H:%M:%S)] $*"; }

log "ts_svc 启动: shards $FIRST..$((NS-1)) / $NS, id-list=$C/ids.txt ($(wc -l < $C/ids.txt) 个)"
PIDS=()
for i in $(seq $FIRST $((NS - 1))); do
  g=${GPUS[$((i % NG))]}
  CUDA_VISIBLE_DEVICES=$g nohup python -u script/data_preprocess/audio_make_timeshift_svc.py \
    --src-dir "$D/audio_timeshift" --spk-dir "$D/spk16k" \
    --spk-map "$D/timeshift_svc_spk_map.tsv" --out-dir "$D/audio_timeshift_svc" \
    --id-list "$C/ids.txt" --shard "$i" --num-shards "$NS" --gpu 0 \
    > /tmp/tssvc_$i.log 2>&1 < /dev/null &
  PIDS+=($!)
  log "  shard $i -> GPU $g pid ${PIDS[-1]}"
done
log "等待 ${#PIDS[@]} 个分片..."
for p in "${PIDS[@]}"; do wait "$p" || log "pid=$p 非0退出"; done
log "ts_svc 完成: $(ls $D/audio_timeshift_svc | wc -l) 个文件"
