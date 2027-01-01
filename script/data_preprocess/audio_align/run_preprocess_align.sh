#!/usr/bin/env bash
# audio_align 预处理多卡启动脚本。
#
# 每张卡一个进程, 用 CUDA_VISIBLE_DEVICES 隔离 + --gpu 0 —— 这是这台机器上的既定做法
# (samoye 有些模块硬编码 .cuda(), 传 --gpu N 会串到 0 号卡)。本脚本没用到那些模块,
# 但保持一致, 免得以后加东西踩坑。
#
# 用法:
#   ./run_preprocess_align.sh "ori,outtune" "1,2,3,4,5,6,7" "--limit 800"
#   ./run_preprocess_align.sh "timeshift"   "1,2,3,4,5,6,7"
#
# 第 2 个参数是**卡号列表**不是卡数 —— 0 号卡上常有别的任务占着显存, 默认排除。
# 日志: /tmp/align_prep_<数据集标签>_<卡号>.log

set -eo pipefail

DATASETS="${1:-timeshift,outtune,ori}"
GPUS="${2:-1,2,3,4,5,6,7}"
EXTRA="${3:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TAG="$(echo "$DATASETS" | tr ',' '-')"

source /home/w-4090/miniconda3/etc/profile.d/conda.sh
conda activate audio_edit

IFS=',' read -r -a GPU_ARR <<< "$GPUS"
NSHARD="${#GPU_ARR[@]}"

# 每个进程限制 CPU 线程数。不设的话 torch 按 nproc 开 OpenMP 线程, NSHARD 个进程
# 各开满会把机器压垮(实测 72 核跑 7 进程 load 冲到 170, 比单进程还慢)。
# 留 1/8 余量给 ffmpeg 解码和写盘。
NCPU="$(nproc)"
export ALIGN_NUM_THREADS="${ALIGN_NUM_THREADS:-$(( NCPU * 7 / 8 / NSHARD > 2 ? NCPU * 7 / 8 / NSHARD : 2 ))}"
echo "每进程 CPU 线程数 ALIGN_NUM_THREADS=$ALIGN_NUM_THREADS (共 $NCPU 核 / $NSHARD 进程)"

# id 列表必须先单独定下来, 否则多个进程会同时去建、互相覆盖。这一步只列目录不碰 GPU。
python "$SCRIPT_DIR/preprocess_align.py" --datasets "$DATASETS" $EXTRA --build-ids-only

PIDS=()
for shard in $(seq 0 $((NSHARD - 1))); do
  gpu="${GPU_ARR[$shard]}"
  CUDA_VISIBLE_DEVICES="$gpu" nohup python "$SCRIPT_DIR/preprocess_align.py" \
      --datasets "$DATASETS" --gpu 0 \
      --shard "$shard" --num-shards "$NSHARD" $EXTRA \
      > "/tmp/align_prep_${TAG}_gpu${gpu}.log" 2>&1 &
  PIDS+=($!)
  echo "shard $shard -> GPU $gpu, 日志 /tmp/align_prep_${TAG}_gpu${gpu}.log"
done

echo "共 $NSHARD 个进程, 等待结束... (tail -f /tmp/align_prep_${TAG}_gpu*.log 看进度)"
fail=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || fail=$((fail + 1))
done

if [ "$fail" -gt 0 ]; then
  echo "有 $fail 个 shard 非正常退出, 检查日志"
  exit 1
fi
echo "全部 shard 结束"
