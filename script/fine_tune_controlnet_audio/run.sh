#!/usr/bin/env bash
# ACE-Step ControlNet 微调启动脚本（单机 8 卡 DDP）
# 用法：cd 到本目录后  bash run.sh   （日志重定向到 train.log）
set -euo pipefail
cd "$(dirname "$0")"

# 释放显存碎片：PyTorch 缓存分配器会把空闲块锁住导致「明明有空闲却分配失败」，
# expandable_segments 让空闲段可回收（报错信息里 PyTorch 自己也提示了这一项）。
export PYTORCH_ALLOC_CONF=expandable_segments:True

# master_port 用 29501，避开其它任务默认的 29500
torchrun --nproc_per_node=8 --master_port=29501 train.py --config config.yaml
