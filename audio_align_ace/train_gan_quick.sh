#!/usr/bin/env bash
# 临时冒烟: start_step=0 让 GAN 分支从第一步就生效, 验证 8 卡 DDP 下 D/G 两步不崩。
# 跑几十步后手动 kill, 不保存 checkpoint。
set -eo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

source /home/w-4090/miniconda3/etc/profile.d/conda.sh
conda activate acestep

NCPU="$(nproc)"
export ALIGN_NUM_THREADS="${ALIGN_NUM_THREADS:-$(( NCPU / 8 > 8 ? 8 : NCPU / 8 ))}"
export OMP_NUM_THREADS="$ALIGN_NUM_THREADS"
export MKL_NUM_THREADS="$ALIGN_NUM_THREADS"
export TOKENIZERS_PARALLELISM=false

torchrun --nproc_per_node=8 --master_port=29505 \
  train.py --config config_gan_quick.yaml --warm-start \
  --ckpt /home/w-4090/projects/audio_edit/models/audio_align_ace/ckpts/latest.pt
