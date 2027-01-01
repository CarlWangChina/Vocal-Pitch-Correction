#!/usr/bin/env bash
# phase4 尾段(2026-10-10): encode -> precheck -> 训练。
# 背景: 编排器 run_phase4_chain.sh 的 encode 步因 $PY_AC 少写 /python 而没跑(日志 91B
# "Permission denied"), 训练因此 2 分钟崩溃(缓存缺少 rvq_codes), 无 ckpt 落盘。
# 本脚本单独补 encode, 并在训练前做 precheck(ids × 3 路 × rvq_codes 全查), 再开训。
set -uo pipefail
R=/home/w-4090/projects/audio_edit
C=/mnt/nvme1n1/audio_edit/cache
PY_AC=/home/w-4090/miniconda3/envs/acestep/bin/python
GPUS=(0 1 2 3 4 5 6 7)
NG=8
log() { echo "[$(date +%F\ %H:%M:%S)] $*"; }

# ---- 0. 从 ids.txt 剔除训练不了 id(缺任一路 npz 的) ----
log "核对 ids.txt × 3 路 cache..."
cd /tmp
ls $C/ori | sed 's/\.npz$//' | sort > h.ori
ls $C/outtune | sed 's/\.npz$//' | sort > h.out
ls $C/timeshift_svc | sed 's/\.npz$//' | sort > h.tss
cp $C/ids.txt ids.cur
cat h.ori h.out h.tss | sort -u > h.all
comm -23 ids.cur h.all > ids_drop.txt
sort -u ids_drop.txt -o ids_drop.txt
N_DROP=$(wc -l < ids_drop.txt)
if [ "$N_DROP" -gt 0 ]; then
  comm -23 ids.cur ids_drop.txt > ids.new
  cp $C/ids.txt $C/ids_phase4_with_bad.txt
  cp ids.new $C/ids.txt
  cp ids_drop.txt $C/ids_phase4_dropped.txt
  log "剔除 $N_DROP 个不可训练 id(已存 $C/ids_phase4_dropped.txt): $(tr '\n' ' ' < ids_drop.txt)"
else
  log "无缺失, ids.txt 不动"
fi
log "训练 ids = $(wc -l < $C/ids.txt)"

# ---- 1. encode_rvq_codes (8 卡, acestep, 码本已有不重训) ----
log "encode_rvq_codes: ori,outtune,timeshift_svc (8 卡)"
cd $R/audio_align_ace_rvq
PIDS=()
for i in $(seq 0 $((NG - 1))); do
  ALIGN_NUM_THREADS=6 CUDA_VISIBLE_DEVICES=${GPUS[$i]} nohup $PY_AC -u encode_rvq_codes.py \
    --id-list $C/ids.txt --datasets ori,outtune,timeshift_svc \
    --shard $i --num-shards $NG --gpu 0 \
    > /tmp/p4_enc_$i.log 2>&1 < /dev/null &
  PIDS+=($!)
  log "  shard $i -> GPU ${GPUS[$i]} pid ${PIDS[-1]}"
done
for p in "${PIDS[@]}"; do wait "$p" || log "encode pid=$p 非0"; done
for i in $(seq 0 $((NG - 1))); do printf "  enc%s: %s\n" $i "$(grep -oE '结束: 完成 [0-9]+, 跳过 [0-9]+, 失败 [0-9]+' /tmp/p4_enc_$i.log | tail -1)"; done
df -h /mnt/nvme1n1 | tail -1
sleep 35

# ---- 2. precheck: ids × 3 路 × rvq_codes 全查, 不全就不开训 ----
log "precheck: 全量核对 rvq_codes..."
$PY_AC - "$C" <<'PY'
import sys, numpy as np
from pathlib import Path
c = Path(sys.argv[1])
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
    print(f"!! 仍有 {len(tot)} 个 id 缺 rvq_codes: {tot[:10]}...")
    (c/"ids_phase4_dropped.txt").write_text("\n".join(tot)+"\n")
    sys.exit(1)
print("PRECHECK_OK: 全部 id 三路 rvq_codes 齐全")
PY
RC=$?
[ $RC -ne 0 ] && { log "!! precheck 未过, 剔除后再跑一次 encode 补漏"; exit 1; }

# ---- 3. 训练 (7 卡, 不热启动) ----
log "--- 训练 7 卡 (phase4, 不热启动) ---"
cd $R/audio_align_ace_rvq
cp -f $R/script/data_preprocess/config_phase4.yaml ./config_phase4.yaml
export PYTORCH_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7
nohup /home/w-4090/miniconda3/envs/acestep/bin/torchrun --nproc_per_node=7 --master_port=29510 \
  train_cur.py --config config_phase4.yaml > train_phase4.log 2>&1 < /dev/null &
TP=$!
log "训练 pid=$TP"
sleep 240
N=$(pgrep -P $TP -c 2>/dev/null || echo 0)
log "torchrun 子进程数=$N (应为 7)"
if [ "$N" -ne 7 ]; then
  log "!! 子进程数不对, train_phase4.log:"
  tail -20 $R/audio_align_ace_rvq/train_phase4.log
  exit 1
fi
grep -E "train [0-9]+|ot_route|ts_route|loss 曲线" $R/audio_align_ace_rvq/train_phase4.log | head -4
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
log "=== 训练已在跑 (7 rank 确认) ==="
