#!/usr/bin/env bash
# 训练编排: 清残留 -> 等数据生成完 -> 7卡 DDP 训练(GPU 1-7, 留 0 号卡空)
# 自守卫: lock 文件防重复启动; 内部 pkill 不会自匹配(本进程名不含目标串)
set -o pipefail
source /home/w-4090/miniconda3/etc/profile.d/conda.sh
conda activate acestep
cd /home/w-4090/projects/audio_edit/audio_align_ace

ROOT=/home/w-4090/projects/audio_edit
IDLIST=$ROOT/data/cache/ids_refine_2k.txt
LOCK=/tmp/train_orch.lock

if [ -f "$LOCK" ]; then
  prev=$(cat "$LOCK" 2>/dev/null)
  if [ -n "$prev" ] && kill -0 "$prev" 2>/dev/null; then
    echo "orchestrator already running (pid $prev), exit"
    exit 0
  fi
fi
echo $$ > "$LOCK"

# 清掉可能残留的旧 wait_and_train(单卡版) 及其已起的训练
pkill -f "wait_and_train" 2>/dev/null
pkill -f "refine_scale.py" 2>/dev/null
pkill -f "torchrun" 2>/dev/null
sleep 3

echo "train_orchestrator: waiting for data generation... ($(date))"
while ! grep -q "ALL DATA DONE" /tmp/gen_refine_data.log 2>/dev/null; do
  sleep 60
done
echo "train_orchestrator: data done at $(date), launching 7-GPU DDP training (GPU 1-7)"

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 torchrun --nproc_per_node=7 --master_port=29501 \
  refine_scale_ddp.py --id-list "$IDLIST" --epochs 15 --out-tag refine_2k \
  > /tmp/refine_2k.log 2>&1
echo "train_orchestrator: training finished at $(date)"
rm -f "$LOCK"
