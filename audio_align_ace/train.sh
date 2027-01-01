#!/usr/bin/env bash
# audio_align_ace 训练启动脚本 (ACE-Step VAE + FSQ 对齐模型)。
#
# 用法:
#   bash train.sh              # 默认 8 卡
#   bash train.sh 8 resume     # 从 latest.pt 续训(同结构)
#   bash train.sh 8 warm       # 热启动: 加载权重(strict=False), 优化器/调度器从零
set -eo pipefail
# 注意: 不要用 set -u。conda.sh 会引用未导出的 PS1 等变量, -u 会在 source 时报错。

NPROC="${1:-8}"
MODE="${2:-}"

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

source /home/w-4090/miniconda3/etc/profile.d/conda.sh
conda activate acestep

NCPU="$(nproc)"
export ALIGN_NUM_THREADS="${ALIGN_NUM_THREADS:-$(( NCPU / NPROC > 8 ? 8 : NCPU / NPROC ))}"
export OMP_NUM_THREADS="$ALIGN_NUM_THREADS"
export MKL_NUM_THREADS="$ALIGN_NUM_THREADS"
export TOKENIZERS_PARALLELISM=false

EXTRA=""
if [ "$MODE" = "resume" ]; then
  EXTRA="--ckpt ${DIR}/../models/audio_align_ace/ckpts/latest.pt"
elif [ "$MODE" = "warm" ]; then
  EXTRA="--warm-start --ckpt /home/w-4090/projects/audio_edit/models/audio_align_mel/ckpts/latest.pt"
fi

torchrun --nproc_per_node="$NPROC" --master_port=29502 train.py --config config.yaml $EXTRA > "$DIR/train.log" 2>&1
