#!/usr/bin/env bash
# 11 首对照: samoye 注入与 pitch_dit 完全相同的 f0_target(rmvpe+softdtw+octave_adapt)。
# 用法: bash run_cmp11.sh [GPU]
set -u
GPU="${1:-0}"
PY=/home/xiaoyu/anaconda3/envs/diffpitcher/bin/python
cd /data/nfs/xiaoyu/audio_edit/pitch_dit/engine || exit 1
OUT=/data/nfs/xiaoyu/audio_edit/pitch_dit/tune_out_11_cmp
mkdir -p "$OUT"
for d in /data/nfs/xiaoyu/audio_edit/pitch_dit/tune_out_11/*/; do
  name=$(basename "$d")
  work=/data/nfs/xiaoyu/audio_test_11_out/${name}__default/work
  f0=$d/f0_target.npy
  [ -f "$f0" ] || { echo "SKIP $name no f0"; continue; }
  [ -d "$work" ] || { echo "SKIP $name no work"; continue; }
  [ -f "$OUT/${name}_samoye.wav" ] && { echo "DONE $name"; continue; }
  echo "=== $name"
  CUDA_VISIBLE_DEVICES=$GPU "$PY" -u scripts/samoye_with_f0.py \
    --work-dir "$work" --f0-npy "$f0" \
    --out-wav "$OUT/${name}_samoye.wav" --gpu 0 >> "$OUT/${name}_samoye.log" 2>&1 \
    && echo "OK $name" || echo "FAIL $name"
done
echo ALL_DONE
