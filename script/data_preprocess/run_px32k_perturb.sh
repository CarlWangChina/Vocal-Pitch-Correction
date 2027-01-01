#!/usr/bin/env bash
# run_px32k_perturb.sh — 给 px32k 那批新入库的 md5 音频(869991 个)生成 f0 -> timeshift -> outtune。
#
# 为什么单独一份、不并进现有目录:
#   audio_ori 现在 = 21447(md5 旧批) + 869991(px32k 新批) = 891438。
#   现有 audio_timeshift(122G)/audio_outtune(128G) 是旧批+old 语料的产物, 都在
#   /mnt/nvme0n1p1, 该盘只剩 ~100G; 而 px32k 这批的产物实测要
#   f0 6.3G + timeshift 90G + outtune 88G ≈ 185G —— 写不下, 会直接写爆盘。
#   所以产物落 /mnt/nvme1n1(983G 空闲), 再软链回 data/ 下, 链路无感。
#   f0 例外: 只有 6.3G, 且 outtune 要读它, 直接写进现有 audio_f0
#   (skip-existing 会自动跳过已算好的 21447 个, 只补 px32k 的)。
#
# 分片口径:
#   - f0: crepe, 吃 GPU。8 分片, 每卡一个(CUDA_VISIBLE_DEVICES=i + --gpu 0)。
#   - timeshift/outtune: rubberband, 纯 CPU。各 12 分片 × 3 workers = 36 并行度
#     (72 核留给正在跑的训练留足 CPU, 实测满载会把训练从 83ms/step 拖到 565ms/step)。
#
# 只处理 px32k: 用 manifest 生成 id 列表显式传入, 不重复算旧批那 21447 个。
#
# 用法: nohup bash run_px32k_perturb.sh > /tmp/px32k_perturb.log 2>&1 < /dev/null &
set -uo pipefail
cd /home/w-4090/projects/audio_edit
source /home/w-4090/miniconda3/etc/profile.d/conda.sh
conda activate audio_edit

D=/mnt/nvme0n1p1/audio_edit/data
N1=/mnt/nvme1n1/audio_edit/data
log() { echo "[$(date +%F\ %H:%M:%S)] $*"; }

mkdir -p "$N1/audio_timeshift_ext" "$N1/audio_outtune_ext" "$D/audio_f0"

# 软链: 让脚本按惯例路径就能访问(不占用 nvme0n1p1 空间)
ln -sfn "$N1/audio_timeshift_ext" "$D/audio_timeshift_ext"
ln -sfn "$N1/audio_outtune_ext"  "$D/audio_outtune_ext"

# ---- id 列表: 只取 px32k 那批(manifest 里 ok/dup 的全部) ----
awk -F'\t' 'BEGIN{OFS="\n"} !/^#/ && NF>1 {print $1}' \
  "$D/audio_ori_ext_manifest.tsv" > "$N1/px32k_ids.txt"
NID=$(wc -l < "$N1/px32k_ids.txt")
log "px32k id 列表: $NID 个 -> $N1/px32k_ids.txt"
if [ "$NID" -lt 800000 ]; then log "!! id 数异常($NID), 退出"; exit 1; fi

# ---- 1) f0 (crepe / GPU): 8 分片, 每卡一个 ----
log "启动 f0: 8 分片(每卡 1 个), 输出 -> $D/audio_f0 (skip-existing 只算新 id)"
F0_PIDS=()
for i in $(seq 0 7); do
  CUDA_VISIBLE_DEVICES=$i nohup python -u script/data_preprocess/audio_make_f0.py \
    --ori-dir "$D/audio_ori" --f0-dir "$D/audio_f0" --gpu 0 \
    --shard $i --num-shards 8 \
    > /tmp/px_f0_$i.log 2>&1 < /dev/null &
  F0_PIDS+=($!)
done
log "f0 pids=${F0_PIDS[*]}"

# ---- 2) timeshift (rubberband / CPU, 不依赖 f0) ----
log "启动 timeshift: 12 分片 × 3 workers -> $N1/audio_timeshift_ext"
TS_PIDS=()
for i in $(seq 0 11); do
  nohup python -u script/data_preprocess/audio_make_timeshift.py \
    --ori-dir "$D/audio_ori" --out-dir "$N1/audio_timeshift_ext" \
    --id-list "$N1/px32k_ids.txt" --shard $i --num-shards 12 --workers 3 \
    > /tmp/px_ts_$i.log 2>&1 < /dev/null &
  TS_PIDS+=($!)
done
log "timeshift pids=${TS_PIDS[*]}"

# ---- 3) 等 f0 结束, 再跑 outtune(outtune 靠 f0 定分割点) ----
log "等 f0 结束..."
for p in "${F0_PIDS[@]}"; do wait "$p" || log "f0 pid=$p 非0退出"; done
F0N=$(find "$D/audio_f0" -name "*.csv" | wc -l)
log "f0 结束: $F0N 个 csv"

log "启动 outtune: 12 分片 × 3 workers -> $N1/audio_outtune_ext"
OT_PIDS=()
for i in $(seq 0 11); do
  nohup python -u script/data_preprocess/audio_make_outtune.py \
    --ori-dir "$D/audio_ori" --f0-dir "$D/audio_f0" \
    --out-dir "$N1/audio_outtune_ext" \
    --id-list "$N1/px32k_ids.txt" --shard $i --num-shards 12 --workers 3 \
    > /tmp/px_ot_$i.log 2>&1 < /dev/null &
  OT_PIDS+=($!)
done
log "outtune pids=${OT_PIDS[*]}"

for p in "${TS_PIDS[@]}"; do wait "$p" || log "timeshift pid=$p 非0退出"; done
log "timeshift 结束: $(find "$N1/audio_timeshift_ext" -name '*.m4a' | wc -l) 个"
for p in "${OT_PIDS[@]}"; do wait "$p" || log "outtune pid=$p 非0退出"; done
log "outtune 结束: $(find "$N1/audio_outtune_ext" -name '*.m4a' | wc -l) 个"
log "全部完成"
