#!/usr/bin/env bash
# 启动增强训练冒烟测试(远程 nohup, 不占 ssh 前台)
set -e
R=/home/w-4090/projects/audio_edit/audio_align_ace_rvq
source /home/w-4090/miniconda3/etc/profile.d/conda.sh
conda activate acestep
cd "$R"
python -m py_compile enhance_timbre.py && echo COMPILE_OK
CUDA_VISIBLE_DEVICES=0 setsid nohup python -u enhance_timbre.py \
  --config config_phase3.yaml \
  --ckpt /home/w-4090/projects/audio_edit/models/audio_align_ace_rvq/ckpts_phase3/latest.pt \
  --ckpt-dir /tmp/enh_verify \
  --steps 6 --batch-size 1 --workers 4 --eval-every 3 --save-every 3 \
  --log-every 1 --baseline-samples 8 --timbre-span-frames 250 \
  > /tmp/enh_verify.log 2>&1 < /dev/null &
PID=$!
sleep 2
echo "launched pid=$PID"
