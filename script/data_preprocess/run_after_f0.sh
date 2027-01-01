#!/usr/bin/env bash
# f0 跑完后接着做: outtune(8 卡分片) -> outtune_svc(8 卡分片)。
# outtune 依赖 f0(audio_make_outtune.py 读 audio_f0/<id>.csv 定分割点), 所以必须先等 f0 结束。
# outtune_svc 依赖 outtune + spk16k(已在别处完成)。
#
# 用法: nohup bash run_after_f0.sh > /tmp/after_f0.log 2>&1 < /dev/null &
set -uo pipefail
cd /home/w-4090/projects/audio_edit
source /home/w-4090/miniconda3/etc/profile.d/conda.sh
conda activate audio_edit

D=/mnt/nvme0n1p1/audio_edit/data
log() { echo "[$(date +%F\ %H:%M:%S)] $*"; }

GPU_N=8

# ---- 0. 等 f0 ----
log "等 f0 结束 (当前 $(ls $D/audio_f0 | wc -l)/21447)..."
while [ "$(ps -eo args | grep -c '[a]udio_make_f0')" -gt 0 ]; do
  sleep 60
done
F0=$(ls $D/audio_f0 | wc -l)
log "f0 结束: $F0 个 csv"
[ "$F0" -lt 21000 ] && { log "!! f0 只有 $F0, 数量异常, 退出"; exit 1; }

# ---- 1. outtune (读 f0, 8 卡分片) ----
log "启动 outtune (8 卡)"
PIDS=()
for i in $(seq 0 $((GPU_N - 1))); do
  CUDA_VISIBLE_DEVICES=$i nohup python -u script/data_preprocess/audio_make_outtune.py \
    --ori-dir "$D/audio_ori" --f0-dir "$D/audio_f0" --out-dir "$D/audio_outtune" \
    --shard $i --num-shards $GPU_N --workers 6 \
    > /tmp/outtune_$i.log 2>&1 < /dev/null &
  PIDS+=($!)
done
log "outtune pids=${PIDS[*]}"
for p in "${PIDS[@]}"; do wait "$p" || log "outtune pid=$p 非0退出"; done
OT=$(ls $D/audio_outtune 2>/dev/null | wc -l)
log "outtune 结束: $OT 个"

# ---- 2. outtune_svc (读 outtune + spk16k, 8 卡分片) ----
log "启动 outtune_svc (8 卡)"
PIDS=()
for i in $(seq 0 $((GPU_N - 1))); do
  CUDA_VISIBLE_DEVICES=$i nohup python -u script/data_preprocess/audio_make_outtune_svc.py \
    --src-dir "$D/audio_outtune" --spk-dir "$D/spk16k" \
    --spk-map "$D/outtune_svc_spk_map.tsv" --out-dir "$D/audio_outtune_svc" \
    --shard $i --num-shards $GPU_N --gpu 0 \
    > /tmp/outtune_svc_$i.log 2>&1 < /dev/null &
  PIDS+=($!)
done
log "outtune_svc pids=${PIDS[*]}"
for p in "${PIDS[@]}"; do wait "$p" || log "outtune_svc pid=$p 非0退出"; done
OS=$(ls $D/audio_outtune_svc 2>/dev/null | wc -l)
log "outtune_svc 结束: $OS 个"

log "=== 汇总: f0=$F0 outtune=$OT outtune_svc=$OS ==="
log "=== AFTER_F0_ALL_DONE ==="
