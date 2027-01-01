#!/bin/bash
# 等 step 3000 的 checkpoint 保存完成后, 停旧训练并 resume 续训。
# 关键: resume 用 --ckpt step3000.pt(不带 --warm-start), 完整续载 model+opt+sched,
#       不是热启动重来; 新 config.yaml 里 rvq_layer_decay + epochs 500 由此生效。
cd /home/w-4090/projects/audio_edit/audio_align_ace_rvq

CKPT=/home/w-4090/projects/audio_edit/models/audio_align_ace_rvq/ckpts/step3000.pt
LOG=restart.log

echo "$(date '+%F %T') 轮询等待 $CKPT ..." >> "$LOG"
while [ ! -f "$CKPT" ]; do
  sleep 60
done
echo "$(date '+%F %T') 检测到 $CKPT, 再等 30s 让 latest.pt 也落盘" >> "$LOG"
sleep 30

echo "$(date '+%F %T') 停旧训练" >> "$LOG"
pkill -9 -f 'train\.py' 2>/dev/null
sleep 5

export PYTORCH_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7

echo "$(date '+%F %T') resume 自 $CKPT" >> "$LOG"
nohup /home/w-4090/miniconda3/envs/acestep/bin/torchrun --nproc_per_node=7 --master_port=29510 train.py \
  --config config.yaml --ckpt "$CKPT" \
  > train.log 2>&1 < /dev/null &
echo "$(date '+%F %T') 已 resume (pid $!)" >> "$LOG"

sleep 40
echo "$(date '+%F %T') 校验:" >> "$LOG"
pgrep -af 'train.py' | head -3 >> "$LOG" 2>&1
grep -m1 '续训自' train.log >> "$LOG" 2>&1 || echo '  (未见续训日志, 需人工查 train.log)' >> "$LOG"
echo 'done' >> "$LOG"
