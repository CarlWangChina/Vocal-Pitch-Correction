#!/usr/bin/env bash
# b12 best.pt 验证: 11 首, median 模式, 复用 b2 那轮的对齐 work, 输出到独立目录
# 用法: bash run_tune11_b12.sh [GPU] [CKPT] [OUT]
set -uo pipefail
GPU=${1:-0}
CKPT=${2:-/data/nfs/xiaoyu/audio_edit/pitch_dit/engine/runs/pitchdit_b12/best.pt}
OUT=${3:-/data/nfs/xiaoyu/audio_edit/pitch_dit/tune_out_11_b12}
ENG=/data/nfs/xiaoyu/audio_edit/pitch_dit/engine
PY=/home/xiaoyu/anaconda3/envs/diffpitcher/bin/python
SRC=/data/nfs/xiaoyu/audio_test_11_input
BASE=/data/nfs/xiaoyu/audio_test_11_out
OLD=/data/nfs/xiaoyu/audio_edit/pitch_dit/tune_out_11
mkdir -p "$OUT"
cd "$ENG" || exit 1

for f in "$BASE"/*__default; do
  nm=$(basename "$f" __default)
  [ -f "$OUT/$nm/result.wav" ] && { echo "skip $nm"; continue; }
  mkdir -p "$OUT/$nm/work"
  for fn in ts_map_refined.npy ts_map.npy target_input.wav reference_input.wav pair_meta.json reference_feature.npy; do
    [ -f "$OLD/$nm/work/$fn" ] && ln -sf "$OLD/$nm/work/$fn" "$OUT/$nm/work/$fn"
  done
  echo "[$(date +%H:%M:%S)] start $nm"
  CUDA_VISIBLE_DEVICES=$GPU "$PY" -u scripts/tune_pipeline.py \
      --src "$SRC/$nm.m4a" --ref "$SRC/${nm}_ref.m4a" --name "$nm" \
      --out-dir "$OUT" --align-from "$OLD/$nm/work" --denoise 0 --gpu 0 \
      --ckpt "$CKPT" --flat-mode median --octave-adapt 1 \
      --baseline "$f/result.wav" \
      > "$OUT/$nm.log" 2>&1
  rc=$?
  echo "[$(date +%H:%M:%S)] done $nm rc=$rc"
done
echo ALL_DONE
