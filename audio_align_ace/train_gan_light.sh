#!/usr/bin/env bash
# GAN 轻量对照: 从 step2000(纯CE 基线) 热启动, adv/fm 权重降到 0.3/0.3,
# start_step=0 立即开 GAN, 存到 audio_align_ace_gan_light。7 卡, 空 GPU0。
# 目标: 在保住音准(acc 不掉)的前提下尽量压 drone。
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

# 热启动自 CE 基线(step2000), 判别器/优化器从零, 立即开轻量 GAN; port 29506
torchrun --nproc_per_node=7 --master_port=29506 \
  train.py --config config_gan_light.yaml --warm-start \
  --ckpt /home/w-4090/projects/audio_edit/models/audio_align_ace_gan/ckpts/step2000.pt
