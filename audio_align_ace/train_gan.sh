#!/usr/bin/env bash
# audio_align_ace GAN 续训: 从老 ace ckpt 热启动(generator 权重复用, 判别器从零),
# 模型单独保存到 models/audio_align_ace_gan。
#
# 用法:
#   bash train_gan.sh 8                                    # 默认 8 卡, 热启动自老 latest.pt
#   bash train_gan.sh 8 /path/to/old.pt                    # 指定热启动 ckpt
set -eo pipefail
# 注意: 不要用 set -u。conda.sh 会引用未导出的 PS1 等变量, -u 会在 source 时报错。

NPROC="${1:-8}"
OLD_CKPT="${2:-/home/w-4090/projects/audio_edit/models/audio_align_ace/ckpts/latest.pt}"

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

source /home/w-4090/miniconda3/etc/profile.d/conda.sh
conda activate acestep

NCPU="$(nproc)"
export ALIGN_NUM_THREADS="${ALIGN_NUM_THREADS:-$(( NCPU / NPROC > 8 ? 8 : NCPU / NPROC ))}"
export OMP_NUM_THREADS="$ALIGN_NUM_THREADS"
export MKL_NUM_THREADS="$ALIGN_NUM_THREADS"
export TOKENIZERS_PARALLELISM=false

# master_port 用 29503, 避免与刚停掉的旧训练(29502) TIME_WAIT 冲突
torchrun --nproc_per_node="$NPROC" --master_port=29503 \
  train.py --config config_gan.yaml --warm-start --ckpt "$OLD_CKPT"
