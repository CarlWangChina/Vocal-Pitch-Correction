#!/usr/bin/env bash
# 条件判别器 GAN(pitch-aware): 判别器吃 feat_ts 音高上下文, 判别"latent 是否匹配音高"
# 而非"是否 on-manifold"。热启动自纯 CE 基线(step2000.pt, acc 0.426), 判别器从零训。
# adv=1.0/fm=0.5, start_step=0 立即开 GAN, 存到 audio_align_ace_gan_cond。7 卡, 空 GPU0。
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

# 热启动自纯 CE 基线(step2000), 判别器/优化器从零, 立即开条件 GAN; port 29507
torchrun --nproc_per_node=7 --master_port=29507 \
  train.py --config config_gan_cond.yaml --warm-start \
  --ckpt /home/w-4090/projects/audio_edit/models/audio_align_ace_gan/ckpts/step2000.pt
