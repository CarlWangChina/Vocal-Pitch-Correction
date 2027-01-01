#!/bin/bash
# 验证集批量出音频（screen 里跑）。用法: eval_batch.sh [n_songs]
set -u
export CUDA_VISIBLE_DEVICES=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ENGINE=/data/nfs/xiaoyu/audio_edit/pitch_dit/engine
PY=/home/xiaoyu/anaconda3/envs/diffpitcher/bin/python
OUT=/data/nfs/xiaoyu/audio_edit/pitch_dit/eval_out_b2
N="${1:-8}"
cd "$ENGINE" || exit 1
mkdir -p "$OUT"
# 取验证集里前 N 首（val 划分固定 seed=2026，与训练 val 完全一致）
i=0
while read -r sid; do
  [ -z "$sid" ] && continue
  i=$((i+1)); [ "$i" -gt "$N" ] && break
  if [ -f "$OUT/$sid/fixed.wav" ]; then echo "skip $sid" >> "$OUT/batch.log"; continue; fi
  echo "=== $sid" >> "$OUT/batch.log"
  "$PY" scripts/eval_window.py --sid "$sid" --out "$OUT/$sid" \
      --ckpt runs/pitchdit_b2/best.pt --config configs/pitchdit_b1_eval.yaml \
      --gpu 0 --save-wav 2>&1 | grep -E "^\{|Error|error" >> "$OUT/batch.log"
done < /data/nfs/xiaoyu/audio_edit/pitch_dit_data/batch1_val_ids.txt
echo "EVAL_BATCH_DONE n=$i" >> "$OUT/batch.log"
