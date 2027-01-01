#!/usr/bin/env bash
# run_ext_ts_svc.sh — 给 ext(px32k) 那批生成 timeshift_svc:
#   内容源 = audio_timeshift_ext(已完成, 869991 个), 音色随机换成另一个人。
#
# 依赖(都已就绪):
#   - 内容源 /mnt/nvme1n1/audio_edit/data/audio_timeshift_ext   (869991 个)
#   - 音色池 $D/spk16k (14143 个 30s 片段)
#   - 映射   $D/timeshift_svc_spk_map_ext.tsv (870037 行, 由 make_spk_map_ext.py 生成)
#   - samoye 三件套(whisper large-v2 / hubert / sovits_spk_1700h)
#
# 资源口径(实测):
#   - 单进程稳态 3.7 s/文件(GPU7 上训练+f0+SVC 共存时)。870037 个 ÷ 8 卡 ≈ 112 GPU 小时。
#   - 显存: 训练(11.4G) + f0(≈3G) + SVC(≈6G) 三者共存实测 21.1G/24.5G —— 接近上限,
#     所以**每卡只放 1 个 SVC 进程**; 等 f0/training 让出后想提速可加大 NPER 再补分片
#     (分片是 files[shard::N] 独立切片 + skip-existing, 随时补起都安全)。
#
# 输出落 /mnt/nvme1n1(nvme0n1p1 只剩 93G, 装不下 ~84G 的产物), 软链回 data/ 无感。
#
# 用法: nohup bash run_ext_ts_svc.sh > /tmp/ext_svc_main.log 2>&1 < /dev/null &
set -uo pipefail
cd /home/w-4090/projects/audio_edit
source /home/w-4090/miniconda3/etc/profile.d/conda.sh
conda activate audio_edit

D=/mnt/nvme0n1p1/audio_edit/data
N1=/mnt/nvme1n1/audio_edit/data
SRC=${SRC:-$N1/audio_timeshift_ext}
OUT_REAL=${OUT_REAL:-$N1/audio_timeshift_svc_ext}
MAP=${MAP:-$D/timeshift_svc_spk_map_ext.tsv}
IDS=${IDS:-$N1/px32k_ids.txt}
NGPU=${NGPU:-8}
NPU=${NPU:-8}
NPER=${NPER:-1}          # 每卡进程数; 显存紧时保持 1
SKIP=${SKIP:-0}          # 从第几个分片号开始起(补起用)
GPUS=${GPUS:-"0 1 2 3 4 5 6 7"}   # 卡列表: 分片 i -> GPUS[i % 卡数] 轮转
log() { echo "[$(date +%F\ %H:%M:%S)] $*"; }

GPUS_ARR=($GPUS)
NGPU=${#GPUS_ARR[@]}
log "GPU 列表: $GPUS (每卡 $NPER 进程 => 共 $NGPU 分片位)"

mkdir -p "$OUT_REAL"
ln -sfn "$OUT_REAL" "$D/audio_timeshift_svc_ext"

log "内容源 $SRC"
log "音色池 $D/spk16k  映射 $MAP"
log "输出   $OUT_REAL (软链 $D/audio_timeshift_svc_ext)"
log "分片   $NPU 个(每卡 $NPER 进程), 从 $SKIP 开始"

PIDS=()
for i in $(seq $SKIP $((NPU - 1))); do
  g=${GPUS_ARR[$((i % NGPU))]}
  CUDA_VISIBLE_DEVICES=$g nohup python -u script/data_preprocess/audio_make_timeshift_svc.py \
    --src-dir "$SRC" --spk-dir "$D/spk16k" --spk-map "$MAP" \
    --out-dir "$OUT_REAL" --id-list "$IDS" \
    --shard "$i" --num-shards "$NPU" --gpu 0 \
    > /tmp/ext_svc_$i.log 2>&1 < /dev/null &
  PIDS+=($!)
  log "  shard $i -> GPU $g pid ${PIDS[-1]}"
done

log "等待 ${#PIDS[@]} 个分片..."
for p in "${PIDS[@]}"; do wait "$p" || log "pid=$p 非0退出"; done
log "全部完成: $(find "$OUT_REAL" -name '*.m4a' | wc -l) 个"
