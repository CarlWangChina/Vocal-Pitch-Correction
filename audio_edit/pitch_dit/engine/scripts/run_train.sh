#!/usr/bin/env bash
# 训练启动命令（搭建完成后由用户决定何时执行; 8×P40 全卡 DDP）。
# 注意: P40 = CC 6.1, fp32 训练; 启动前必须过 scripts/precheck_dataset.py 的门。
set -e
ENGINE="$(cd "$(dirname "$0")/.." && pwd)"
PY=/home/xiaoyu/anaconda3/envs/diffpitcher/bin/python
cd "$ENGINE"

# 1) 预检（硬门）
$PY scripts/precheck_dataset.py \
  --root /data/nfs/xiaoyu/audio_edit/pitch_dit_data \
  --ids  /data/nfs/xiaoyu/audio_edit/pitch_dit_data/ids.txt

# 2) 单卡 timing-test（先确认每步墙钟）
CUDA_VISIBLE_DEVICES=0 $PY -m pitchdit.train --config configs/pitchdit.yaml --timing-test

# 3) 8 卡 DDP（torchrun; NCCL 在 P40 上正常, 不需要特殊参数）
torchrun --nproc_per_node=8 -m pitchdit.train --config configs/pitchdit.yaml
