#!/usr/bin/env bash
# phase4 全链(old 整曲语料, 2026-10-08 用户指令):
#   [前置] outtune(old, run_outtune_old.sh 已单独启动) ∥ timeshift_svc(old)
#   -> preprocess_align(7卡, audio_edit) -> add_align_mel(14分片, float16)
#   -> encode_rvq_codes(7卡, acestep) -> 训练(7卡, 不热启动, best+latest, loss csv)
#
# env 口径照 phase3 跑通的 run_encode_noise.sh: 预处理/mel 用 audio_edit, 编码用 acestep。
# 步与步之间 sleep 35, 给正被替换的 .npz 留 close 时间(npz 原子替换, 但同一 .tmp 名并发会互覆盖)。
# 用法: nohup bash run_phase4_chain.sh > /tmp/phase4_chain.log 2>&1 < /dev/null &
set -uo pipefail
R=/home/w-4090/projects/audio_edit
D=/mnt/nvme0n1p1/audio_edit/data
C=/mnt/nvme1n1/audio_edit/cache
PY_AE=/home/w-4090/miniconda3/envs/audio_edit/bin/python
PY_AC=/home/w-4090/miniconda3/envs/acestep/bin
NSVC=${NSVC:-14}
NG=${NG:-7}
GPUS=(1 2 3 4 5 6 7)
log() { echo "[$(date +%F\ %H:%M:%S)] $*"; }

sleep 35

# ---- 0. 等前置生成(outtune / timeshift_svc)结束 ----
log "等前置生成(outtune / timeshift_svc)..."
while [ "$(ps -eo args | grep -cE '[a]udio_make_outtune|[a]udio_make_timeshift_svc')" -gt 0 ]; do sleep 60; done
NID=$(wc -l < $C/ids.txt)
OT=$(ls $D/audio_outtune 2>/dev/null | wc -l)
TS=$(ls $D/audio_timeshift_svc 2>/dev/null | wc -l)
log "前置完成: ids=$NID outtune=$OT timeshift_svc=$TS"

# ---- 1. preprocess_align: ori + outtune + timeshift_svc (7 卡, audio_edit) ----
log "--- 1) preprocess_align (ori,outtune,timeshift_svc) 7 卡 ---"
cd $R/script/data_preprocess/audio_align
export ALIGN_NUM_THREADS=6
CUDA_VISIBLE_DEVICES=${GPUS[0]} $PY_AE -u preprocess_align.py \
  --datasets ori,outtune,timeshift_svc --id-list $C/ids.txt --build-ids-only 2>&1 | tail -3
PIDS=()
for i in $(seq 0 $((NG - 1))); do
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} nohup $PY_AE -u preprocess_align.py \
    --datasets ori,outtune,timeshift_svc --id-list $C/ids.txt --gpu 0 \
    --shard $i --num-shards $NG \
    > /tmp/p4_pre_$i.log 2>&1 < /dev/null &
  PIDS+=($!)
done
for p in "${PIDS[@]}"; do wait "$p" || log "preprocess pid=$p 非0"; done
for i in $(seq 0 $((NG - 1))); do printf "  pre%s: %s\n" $i "$(grep -oE '结束: 完成 [0-9]+ / 共 [0-9]+, 跳过 [0-9]+, 失败 [0-9]+' /tmp/p4_pre_$i.log | tail -1)"; done
df -h /mnt/nvme1n1 | tail -1
sleep 35

# ---- 2. add_align_mel: outtune + timeshift_svc (14 分片, CPU, float16) ----
log "--- 2) add_align_mel (outtune,timeshift_svc) x$NSVC float16 ---"
cd $R/script/data_preprocess/audio_align
PIDS=()
for i in $(seq 0 $((NSVC - 1))); do
  ALIGN_NUM_THREADS=4 nohup $PY_AE -u add_align_mel.py \
    --datasets outtune,timeshift_svc --id-list $C/ids.txt --mel-dtype float16 \
    --shard $i --num-shards $NSVC > /tmp/p4_mel_$i.log 2>&1 < /dev/null &
  PIDS+=($!)
done
for p in "${PIDS[@]}"; do wait "$p" || log "mel pid=$p 非0"; done
for i in $(seq 0 $((NSVC - 1))); do printf "  mel%s: %s\n" $i "$(grep -oE '结束: 加 mel [0-9]+, 跳过 [0-9]+, 失败 [0-9]+' /tmp/p4_mel_$i.log | tail -1)"; done
df -h /mnt/nvme1n1 | tail -1
sleep 35

# ---- 3. encode_rvq_codes: ori + outtune + timeshift_svc (7 卡, acestep) ----
log "--- 3) encode_rvq_codes (ori,outtune,timeshift_svc) 7 卡 ---"
cd $R/audio_align_ace_rvq
PIDS=()
for i in $(seq 0 $((NG - 1))); do
  ALIGN_NUM_THREADS=6 CUDA_VISIBLE_DEVICES=${GPUS[$i]} nohup $PY_AC -u encode_rvq_codes.py \
    --id-list $C/ids.txt --datasets ori,outtune,timeshift_svc \
    --shard $i --num-shards $NG --gpu 0 \
    > /tmp/p4_enc_$i.log 2>&1 < /dev/null &
  PIDS+=($!)
done
for p in "${PIDS[@]}"; do wait "$p" || log "encode pid=$p 非0"; done
for i in $(seq 0 $((NG - 1))); do printf "  enc%s: %s\n" $i "$(grep -oE '结束: 完成 [0-9]+, 跳过 [0-9]+, 失败 [0-9]+' /tmp/p4_enc_$i.log | tail -1)"; done
df -h /mnt/nvme1n1 | tail -1
sleep 35

# ---- 4. 训练 (7 卡, 从零, 不热启动) ----
log "--- 4) 训练 7 卡 (phase4, 不热启动) ---"
cd $R/audio_align_ace_rvq
cp -f $R/script/data_preprocess/config_phase4.yaml ./config_phase4.yaml
export PYTORCH_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7
nohup $PY_AC/torchrun --nproc_per_node=7 --master_port=29510 train_cur.py \
  --config config_phase4.yaml > train_phase4.log 2>&1 < /dev/null &
TP=$!
log "训练 pid=$TP"
sleep 150
N=$(pgrep -P $TP -c 2>/dev/null || echo 0)
log "torchrun 子进程数=$N (应为 7); 若不对看 train_phase4.log"
grep -E "train [0-9]+|ot_route|ts_route|loss 曲线" train_phase4.log | head -5
tail -3 train_phase4.log
log "=== PHASE4_CHAIN_DONE (训练在后台继续) ==="
