#!/usr/bin/env bash
# 11 首整曲真实修音测试 (pitch_dit + softdtw/rmspe 管线)
# 复用 /data/nfs/xiaoyu/audio_test_11_out/<name>__default/work 的对齐结果(含 denoise 后的用户音频)
# 用法: bash run_tune11.sh [GPU] [CKPT]
set -uo pipefail
GPU=${1:-0}
CKPT=${2:-/data/nfs/xiaoyu/audio_edit/pitch_dit/engine/runs/pitchdit_b2/best.pt}
ENG=/data/nfs/xiaoyu/audio_edit/pitch_dit/engine
PY=/home/xiaoyu/anaconda3/envs/diffpitcher/bin/python
SRC=/data/nfs/xiaoyu/audio_test_11_input
BASE=/data/nfs/xiaoyu/audio_test_11_out
OUT=/data/nfs/xiaoyu/audio_edit/pitch_dit/tune_out_11
mkdir -p "$OUT"
cd "$ENG" || exit 1

for f in "$BASE"/*__default; do
  nm=$(basename "$f" __default)
  [ -f "$OUT/$nm/result.wav" ] && { echo "skip $nm"; continue; }
  echo "[$(date +%H:%M:%S)] start $nm"
  CUDA_VISIBLE_DEVICES=$GPU "$PY" -u scripts/tune_pipeline.py \
      --src "$SRC/$nm.m4a" --ref "$SRC/${nm}_ref.m4a" --name "$nm" \
      --out-dir "$OUT" --align-from "$f/work" --denoise 0 --gpu 0 \
      --ckpt "$CKPT" --baseline "$f/result.wav" \
      > "$OUT/$nm.log" 2>&1
  rc=$?
  echo "[$(date +%H:%M:%S)] done $nm rc=$rc"
done
echo ALL_DONE
