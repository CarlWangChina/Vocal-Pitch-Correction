#!/usr/bin/env bash
# 7 卡续训: 空出 GPU0(CUDA_VISIBLE_DEVICES=1..7), 从 gan latest.pt 恢复完整状态
# (model+optimizer+scheduler+discriminator+opt_d+step), 继续 GAN 训练。
set -eo pipefail
# 注意: 不要用 set -u。conda.sh 会引用未导出的 PS1 等变量, -u 会在 source 时报错。

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

source /home/w-4090/miniconda3/etc/profile.d/conda.sh
conda activate acestep

# 只用 1-7 号卡, 0 号卡留给别的任务
export CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7

NCPU="$(nproc)"
export ALIGN_NUM_THREADS="${ALIGN_NUM_THREADS:-8}"
export OMP_NUM_THREADS="$ALIGN_NUM_THREADS"
export MKL_NUM_THREADS="$ALIGN_NUM_THREADS"
export TOKENIZERS_PARALLELISM=false

# 续训(非 --warm-start, 恢复完整状态); port 29504 避开刚停的 29503 TIME_WAIT
torchrun --nproc_per_node=7 --master_port=29504 \
  train.py --config config_gan.yaml \
  --ckpt /home/w-4090/projects/audio_edit/models/audio_align_ace_gan/ckpts/latest.pt
