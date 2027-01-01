#!/usr/bin/env bash
# 等 gen_refine_data_2k.sh 跑完后自动开训 refine_2k (7卡 DDP, 留 0 号卡空)
set -o pipefail
source /home/w-4090/miniconda3/etc/profile.d/conda.sh
conda activate acestep
cd /home/w-4090/projects/audio_edit/audio_align_ace

ROOT=/home/w-4090/projects/audio_edit
IDLIST=$ROOT/data/cache/ids_refine_2k.txt

echo "wait_and_train: waiting for data generation..."
while ! grep -q "ALL DATA DONE" /tmp/gen_refine_data.log 2>/dev/null; do
  sleep 60
done
echo "wait_and_train: data done at $(date), launching 7-GPU DDP training (GPU 1-7)"
CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 torchrun --nproc_per_node=7 --master_port=29501 \
  refine_scale_ddp.py --id-list "$IDLIST" --epochs 15 --out-tag refine_2k \
  > /tmp/refine_2k.log 2>&1
echo "wait_and_train: training finished at $(date)"
