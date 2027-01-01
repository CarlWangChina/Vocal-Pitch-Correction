#!/usr/bin/env bash
# 11 首整曲修音测试 — prepitch 模式 (WORLD 按 target f0 预变调 → pitch_dit 音质精修)
set -uo pipefail
GPU=${1:-0}
CKPT=${2:-/data/nfs/xiaoyu/audio_edit/pitch_dit/engine/runs/pitchdit_b2/best.pt}
ENG=/data/nfs/xiaoyu/audio_edit/pitch_dit/engine
PY=/home/xiaoyu/anaconda3/envs/diffpitcher/bin/python
SRC=/data/nfs/xiaoyu/audio_test_11_input
BASE=/data/nfs/xiaoyu/audio_test_11_out
OUT=${OUT:-/data/nfs/xiaoyu/audio_edit/pitch_dit/tune_out_11_prepitch}
mkdir -p "$OUT"
cd "$ENG" || exit 1
for f in "$BASE"/*__default; do
  nm=$(basename "$f" __default)
  [ -f "$OUT/$nm/result.wav" ] && { echo "skip $nm"; continue; }
  echo "[$(date +%H:%M:%S)] start $nm"
  CUDA_VISIBLE_DEVICES=$GPU "$PY" -u scripts/tune_pipeline.py \
      --src "$SRC/$nm.m4a" --ref "$SRC/${nm}_ref.m4a" --name "$nm" \
      --out-dir "$OUT" --align-from "$f/work" --denoise 0 --gpu 0 \
      --flat-mode prepitch --ckpt "$CKPT" --baseline "$f/result.wav" \
      > "$OUT/$nm.log" 2>&1
  echo "[$(date +%H:%M:%S)] done $nm rc=$?"
done
echo ALL_DONE
