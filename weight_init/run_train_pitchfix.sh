#!/usr/bin/env bash
set -euo pipefail
W=/home/w-4090/projects/audio_edit/weight_init
CFG=$W/pitchfix_config.yaml
OUT=${OUT:-$W/runs/pitchfix_kp_dtw_20261105}
PORT=${PORT:-29546}
mkdir -p "$OUT"
cd "$W"
export CUDA_VISIBLE_DEVICES=2,3,4,5,6,7
export PYTORCH_ALLOC_CONF=expandable_segments:True
ARGS=(--config "$CFG" --ckpt-dir "$OUT")
if [ -f "$OUT/latest.pt" ]; then
  ARGS+=(--ckpt "$OUT/latest.pt")
else
  ARGS+=(--warm-start)
fi
exec /home/w-4090/miniconda3/envs/acestep/bin/torchrun \
  --nproc_per_node=6 --master_port="$PORT" "$W/train_pitchfix.py" "${ARGS[@]}"
