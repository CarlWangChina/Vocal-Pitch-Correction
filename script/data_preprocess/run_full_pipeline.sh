#!/usr/bin/env bash
# 全自动数据管线: 等传输完成 -> 删同名旧数据 -> ids.txt -> f0∥timeshift -> outtune -> preprocess_align
# 用法: nohup bash run_full_pipeline.sh > /tmp/full_pipeline.log 2>&1 < /dev/null &
set -o pipefail
cd /home/w-4090/projects/audio_edit
source /home/w-4090/miniconda3/etc/profile.d/conda.sh
conda activate audio_edit

log() { echo "[$(date +%F\ %H:%M:%S)] $*"; }
WORKERS=32

# ---- 0. 等待传输完成(m4a 到 20000) ----
log "等待传输完成..."
M4A=0
for i in $(seq 1 960); do   # 960 * 30s = 8h 上限
  M4A=$(ls data/audio_ori/*.m4a 2>/dev/null | wc -l)
  [ "$M4A" -ge 20000 ] && break
  [ $((i % 20)) -eq 0 ] && log "等待中 m4a=$M4A/20000"
  sleep 30
done
if [ "$M4A" -lt 20000 ]; then
  log "!! 超时仍只有 m4a=$M4A/20000, 退出(需人工检查传输)"; exit 1
fi
log "传输完成 m4a=$M4A"

# ---- 1. 删同名旧数据 + 重生成 ids.txt ----
log "删同名旧数据 + 重生成 ids.txt"
if ! bash script/data_preprocess/run_after_transfer.sh; then
  log "!! run_after_transfer.sh 失败, 退出"; exit 1
fi
IDS=$(wc -l < data/cache/ids.txt)
log "ids.txt = $IDS (应 23875)"
[ "$IDS" -ne 23875 ] && { log "!! ids.txt 行数不对, 退出"; exit 1; }

# ---- 2. f0(8卡 GPU) ∥ timeshift(全量 CPU) ----
log "启动 f0(8卡) 与 timeshift(全量)"
F0_PIDS=()
for i in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES=$i nohup python script/data_preprocess/audio_make_f0.py \
    --gpu 0 --shard $i --num-shards 8 > /tmp/align_f0_$i.log 2>&1 < /dev/null &
  F0_PIDS+=($!)
done
nohup python script/data_preprocess/audio_make_timeshift.py \
  --id-list data/cache/ids.txt --no-skip-existing --workers "$WORKERS" \
  > /tmp/align_timeshift.log 2>&1 < /dev/null &
TS_PID=$!
log "f0 pids=${F0_PIDS[*]} timeshift pid=$TS_PID"

for pid in "${F0_PIDS[@]}"; do wait "$pid" || log "f0 pid=$pid 非0退出"; done
log "f0 结束"
wait "$TS_PID" || log "timeshift 非0退出"
log "timeshift 结束"

# ---- 3. outtune(依赖 f0; 与 timeshift 错开避免 CPU 抢占) ----
log "outtune"
python script/data_preprocess/audio_make_outtune.py --workers "$WORKERS" > /tmp/align_outtune.log 2>&1
log "outtune 结束"

# ---- 4. timeshift 全量重生成后, 旧 timeshift cache 全部作废 ----
log "清空旧 timeshift cache"
rm -f data/cache/timeshift/*.npz

# ---- 5. preprocess_align(7卡) ----
log "preprocess_align"
bash script/data_preprocess/audio_align/run_preprocess_align.sh "timeshift,outtune,ori" "1,2,3,4,5,6,7"

log "=== ALL_DONE ==="
