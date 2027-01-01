#!/usr/bin/env bash
# ext 全链编排 (2026-10-15, 用户指令):
#   等 svc 跑完 -> [清旧派生音频腾空间] -> preprocess_align(3 路, 7 卡)
#   -> add_align_mel(float16, 14 分片) -> encode_rvq_codes(7 卡, acestep)
#   -> precheck 门禁 -> 训练(7 卡, 从零, 不热启动, 独立 ckpt/日志/csv)
#
# env 口径照 phase3/phase4 跑通的 run_encode_noise.sh / run_phase4_chain.sh:
#   预处理/mel 用 audio_edit, 编码/训练用 acestep; 每步之间 sleep 35 给 npz 原子替换留 close 时间。
# 用法: nohup bash run_ext_chain.sh > /tmp/ext_chain.log 2>&1 < /dev/null &
set -uo pipefail
R=/home/w-4090/projects/audio_edit
N0=/mnt/nvme0n1p1/audio_edit
N1=/mnt/nvme1n1/audio_edit
D=$N0/data
C=$N1/cache
PY_AE=/home/w-4090/miniconda3/envs/audio_edit/bin/python
PY_AC=/home/w-4090/miniconda3/envs/acestep/bin/python
NSVC=${NSVC:-14}
NG=${NG:-7}
GPUS=(1 2 3 4 5 6 7)
log() { echo "[$(date +%F\ %H:%M:%S)] $*"; }

log "=== ext 全链启动 (pid $$) ==="
log "ids = $C/ids_ext.txt ($(wc -l < $C/ids_ext.txt) 个)"

# ---- 0. 等 svc 结束 ----
log "等 svc(timeshift_svc_ext)生成结束..."
while [ "$(ps -eo args | grep -c '[a]udio_make_timeshift_svc.py')" -gt 0 ]; do sleep 120; done
SVCN=$(ls -L $D/audio_timeshift_svc_ext 2>/dev/null | wc -l)
log "svc 完成: $SVCN 个"
[ "$SVCN" -lt 860000 ] && log "!! svc 产物偏少, 继续但请留意"

# ---- 0b. 腾空间: 旧语料派生音频(可由 audio_ori_old 再生; id 不在 ext 集合内) ----
# 实测: 缓存需 2.814 MB/id × 869991 = 2.23 TiB, 两盘可用 2.09 TiB -> 缺 ~140 GiB。
# 只删最小的必要集: audio_timeshift(123G) + audio_outtune(128G) = 251G, 留 110G 余量。
# **保留** audio_timeshift_svc(75G) —— 增强训练的 --neg-dir 要用它。
# **不动**: audio_ori_old(源语料本体)、audio_ori/audio_*_ext(本次训练语料)、任何模型权重。
DEL_DIRS="audio_timeshift audio_outtune"
log "--- 0b) 腾空间: 删旧派生音频 [$DEL_DIRS] ---"
for d in $DEL_DIRS; do
  if [ -d "$D/$d" ]; then
    log "  删 $d ($(du -sh $D/$d 2>/dev/null | cut -f1))"
    rm -rf "$D/$d"
  fi
done
df -h /mnt/nvme0n1p1 /mnt/nvme1n1 | grep -v Filesystem
FREE_K=$(df --output=avail /mnt/nvme0n1p1 /mnt/nvme1n1 | tail -n +2 | paste -sd+ | bc)
log "两盘可用 $((FREE_K/1024/1024)) GiB (model25 估算需要 ~1450 GiB)"
if [ "$FREE_K" -lt 1500000000 ]; then log "!! 空间可能不够, 仍继续(skip-existing 可续)"; fi

# 同步 ids.txt 为 ext 列表(训练器读 config 里的 id_list, 已指向 ids.txt)
cp -f $C/ids_ext.txt $C/ids.txt
log "ids.txt 已切到 ext 列表 ($(wc -l < $C/ids.txt) 个)"

# ---- 1. preprocess_align: ori + outtune + timeshift_svc (7 卡) ----
# --grid model25: ppg/vec 均值池化到 25Hz 模型网格落盘(f0/pd 保持 100Hz)。与训练端读取
# 严格等价(verify_model25_v2: 同进程单次提取两侧 max|Δ|=0), 每 id 2.8MB -> ~1.67MB,
# 87 万全量 ~2.2TB -> ~1.4TB, 不删任何东西即可全量跑。
log "--- 1) preprocess_align (ori,outtune,timeshift_svc) $NG 卡 [grid=model25] ---"
cd $R/script/data_preprocess/audio_align
export ALIGN_NUM_THREADS=6
CUDA_VISIBLE_DEVICES=${GPUS[0]} $PY_AE -u preprocess_align.py \
  --datasets ori,outtune,timeshift_svc --id-list $C/ids.txt --cache-dir $C --grid model25 --build-ids-only 2>&1 | tail -3
PIDS=()
for i in $(seq 0 $((NG - 1))); do
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} nohup $PY_AE -u preprocess_align.py \
    --datasets ori,outtune,timeshift_svc --id-list $C/ids.txt --cache-dir $C --grid model25 --gpu 0 \
    --shard $i --num-shards $NG \
    > /tmp/ext_pre_$i.log 2>&1 < /dev/null &
  PIDS+=($!)
done
for p in "${PIDS[@]}"; do wait "$p"; done
for i in $(seq 0 $((NG - 1))); do printf "  pre%s: %s\n" $i "$(grep -oE '结束: 完成 [0-9]+ / 共 [0-9]+, 跳过 [0-9]+, 失败 [0-9]+' /tmp/ext_pre_$i.log | tail -1)"; done
df -h /mnt/nvme1n1 | tail -1
sleep 35

# ---- 2. add_align_mel: outtune + timeshift_svc (14 分片, CPU, float16) ----
# --grid model25: mel 池化到 25Hz 落盘(与 dataset._pool(mel,4,n) 严格等价), 体积再省 3/4。
log "--- 2) add_align_mel (outtune,timeshift_svc) x$NSVC float16 [grid=model25] ---"
PIDS=()
for i in $(seq 0 $((NSVC - 1))); do
  ALIGN_NUM_THREADS=4 nohup $PY_AE -u add_align_mel.py \
    --datasets outtune,timeshift_svc --id-list $C/ids.txt --cache-dir $C --mel-dtype float16 \
    --grid model25 --shard $i --num-shards $NSVC > /tmp/ext_mel_$i.log 2>&1 < /dev/null &
  PIDS+=($!)
done
for p in "${PIDS[@]}"; do wait "$p"; done
for i in $(seq 0 $((NSVC - 1))); do printf "  mel%s: %s\n" $i "$(grep -oE '结束: 加 mel [0-9]+.*' /tmp/ext_mel_$i.log | tail -1)"; done
sleep 35

# ---- 3. encode_rvq_codes: ori + outtune + timeshift_svc (7 卡, acestep) ----
log "--- 3) encode_rvq_codes (ori,outtune,timeshift_svc) $NG 卡 ---"
PIDS=()
for i in $(seq 0 $((NG - 1))); do
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} nohup $PY_AC -u $R/audio_align_ace_rvq/encode_rvq_codes.py \
    --datasets ori,outtune,timeshift_svc --id-list $C/ids.txt --cache-dir $C \
    --gpu 0 --codebook-path $R/audio_align_ace_rvq/rvq_codebook.npy \
    --shard $i --num-shards $NG > /tmp/ext_enc_$i.log 2>&1 < /dev/null &
  PIDS+=($!)
done
for p in "${PIDS[@]}"; do wait "$p"; done
for i in $(seq 0 $((NG - 1))); do printf "  enc%s: %s\n" $i "$(grep -oE '结束: 完成 [0-9]+.*' /tmp/ext_enc_$i.log | tail -1)"; done
sleep 35

# ---- 4. precheck 门禁 ----
log "--- 4) precheck 门禁 ---"
$PY_AE - <<'PYEOF'
import sys
from pathlib import Path
import numpy as np
c = Path("/mnt/nvme1n1/audio_edit/cache")
ids = [l.strip() for l in (c/"ids.txt").read_text().splitlines() if l.strip()]
bad = {}
for d in ("ori", "outtune", "timeshift_svc"):
    miss = []
    for sid in ids:
        p = c/d/f"{sid}.npz"
        if not p.exists():
            miss.append(sid); continue
        with np.load(p, allow_pickle=False) as z:
            if "rvq_codes" not in z.files:
                miss.append(sid)
    bad[d] = miss
    print(f"  {d}: 缺 {len(miss)}")
tot = sorted(set(sum(bad.values(), [])))
if tot:
    print(f"!! 仍有 {len(tot)} 个 id 缺 rvq_codes")
    (c/"ids_ext_dropped.txt").write_text("\n".join(tot)+"\n")
    sys.exit(1)
print("PRECHECK_OK")
PYEOF
RC=$?
if [ $RC -ne 0 ]; then log "!! precheck 未过, 剔除后重建 ids.txt 再跑"; 
  comm -23 <(sort $C/ids.txt) <(sort $C/ids_ext_dropped.txt) > $C/ids.txt.new
  mv $C/ids.txt.new $C/ids.txt
  log "剔除后 ids = $(wc -l < $C/ids.txt)"; exit 1
fi

# ---- 5. 训练 (7 卡, 从零, 不热启动, 独立产物) ----
log "--- 5) 训练 7 卡 (ext, 从零, 不热启动) ---"
cd $R/audio_align_ace_rvq
cp -f $R/script/data_preprocess/config_ext.yaml ./config_ext.yaml
mkdir -p $N0/models/audio_align_ace_rvq/ckpts_ext
export PYTORCH_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7
nohup /home/w-4090/miniconda3/envs/acestep/bin/torchrun --nproc_per_node=7 --master_port=29510 \
  train_cur.py --config config_ext.yaml > train_ext.log 2>&1 < /dev/null &
TP=$!
log "训练 pid=$TP"
sleep 240
N=$(pgrep -P $TP -c 2>/dev/null || echo 0)
log "torchrun 子进程数=$N (应为 7)"
if [ "$N" -ne 7 ]; then log "!! 子进程数不对"; tail -20 train_ext.log; exit 1; fi
grep -E "train [0-9]+|ot_route|ts_route|loss 曲线|续训|热启动" train_ext.log | head -5
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
log "=== ext 全链完成, 训练已在跑 ==="
