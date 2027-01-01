#!/bin/bash
# 新一轮训练(phase 2): CE 已饱和(step6000 起 5200 步无趋势) + 新增 L2 软读出对齐项
# (rvq_soft_l2_weight: 0.5) -> 从 RVQ 自己的 ckpt 热启动(仅模型权重, 结构未变全部搬),
# 优化器/调度全新(warmup->cosine 500 epoch), ckpt 写到新目录 ckpts_phase2,
# 不覆盖旧 phase 的 step1000~11000(留着做对比)。物理 1-7 卡, 0 卡留给推理。
cd /home/w-4090/projects/audio_edit/audio_align_ace_rvq || exit 1

# 停掉任何残留训练进程(幂等)。注意 worker 的 cmdline 是裸 `train.py`,
# 不能用带全路径的 'audio_align_ace_rvq/train.py' 去 pkill(匹配不到)。
pkill -9 -f 'train\.py' 2>/dev/null
sleep 1

export PYTORCH_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7

CKPT=/home/w-4090/projects/audio_edit/models/audio_align_ace_rvq/ckpts/latest.pt
OUT=/home/w-4090/projects/audio_edit/models/audio_align_ace_rvq/ckpts_phase2

nohup /home/w-4090/miniconda3/envs/acestep/bin/torchrun --nproc_per_node=7 --master_port=29510 train.py \
  --config config.yaml --ckpt "$CKPT" --warm-start --ckpt-dir "$OUT" \
  > train_phase2.log 2>&1 < /dev/null &

echo "launched train phase2 (pid $!)"
sleep 3
pgrep -af 'train.py' | head
