#!/usr/bin/env bash
# audio_align_ace 编码启动脚本: 把 ori 音频编成 VAE FSQ 码。
#
# 用法:
#   bash encode_fsq_codes.sh scale        # 第一步: 算全局 scale 存 fsq_scale.npy
#   bash encode_fsq_codes.sh              # 第二步: 8 卡并行全量编码(断点续跑)
#   bash encode_fsq_codes.sh 4            # 用 4 卡
set -eo pipefail

MODE="${1:-run}"          # run | scale
NPROC="${2:-8}"           # scale 模式忽略此参数

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

source /home/w-4090/miniconda3/etc/profile.d/conda.sh
conda activate acestep

NCPU="$(nproc)"
export ALIGN_NUM_THREADS="${ALIGN_NUM_THREADS:-$(( NCPU / NPROC > 8 ? 8 : NCPU / NPROC ))}"
export OMP_NUM_THREADS="$ALIGN_NUM_THREADS"
export MKL_NUM_THREADS="$ALIGN_NUM_THREADS"

if [ "$MODE" = "scale" ]; then
  echo "[scale] 算全局 FSQ scale (采样 200 首)..."
  python encode_fsq_codes.py --compute-scale --scale-limit 200 --gpu 0
  exit 0
fi

echo "[encode] $NPROC 卡并行编码 ori -> FSQ 码..."
for i in $(seq 0 $((NPROC - 1))); do
  CUDA_VISIBLE_DEVICES=$i nohup python encode_fsq_codes.py --gpu 0 \
    --shard $i --num-shards $NPROC > /tmp/encode_fsq_$i.log 2>&1 </dev/null &
done
echo "已启动 $NPROC 个进程, 日志在 /tmp/encode_fsq_*.log"
echo "进度查看: tail -f /tmp/encode_fsq_0.log"
