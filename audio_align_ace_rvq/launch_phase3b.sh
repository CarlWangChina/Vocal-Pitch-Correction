#!/bin/bash
# phase 3 续跑(5 天期): 从 ckpts_phase3/latest.pt (step 120000) 继续, 再训 ~73000 步。
#
# 配置不变 (config_phase3.yaml: epochs=10000 -> total_steps=230000) —— 调度器状态
# (last_epoch=120000) 从 ckpt 完整恢复, lr_lambda 用同一个 total 重建, 所以 lr 从
# ~9.4e-5 无缝续降, **不跳变**(与 phase2->phase3 的重启不同, 那次是 epochs 变了)。
#
# --max-steps 是**绝对步数**(代码里 global_step 从 ckpt 续起, 超过即 break):
#   120000 + 73000 步 = 193000;  实测 5.92 s/步(含 eval) -> 73000 步 ≈ 5.00 天。
#
# 安全性: 物理卡 0 留给推理, 用 1-7; ckpt 继续写 ckpts_phase3(不覆盖已有 step*.pt);
# cache/outtune_noise 已在位(15894 npz), 不重建。
set -uo pipefail

cd /home/w-4090/projects/audio_edit/audio_align_ace_rvq || exit 1

R=/home/w-4090/projects/audio_edit
PY=/home/w-4090/miniconda3/envs/acestep/bin
CFG=config_phase3.yaml
CKPT=$R/models/audio_align_ace_rvq/ckpts_phase3/latest.pt
CKPT2=$R/models/audio_align_ace_rvq/ckpts_phase3
LOG=train_phase3b.log
STEP_TARGET=${STEP_TARGET:-193000}

echo "=== 启动前检查 ==="
[ -f "$CFG" ]  || { echo "!! 缺 $CFG"; exit 1; }
[ -f "$CKPT" ] || { echo "!! 缺续训 ckpt: $CKPT"; exit 1; }
[ -d "$R/data/cache/outtune_noise" ] || { echo "!! 缺 cache/outtune_noise"; exit 1; }
N_NPZ=$(ls -1 "$R/data/cache/outtune_noise" | wc -l)
echo "cache/outtune_noise npz: $N_NPZ (需 15894)"
[ "$N_NPZ" -ge 15894 ] || { echo "!! npz 不足"; exit 1; }
grep -q "ot_route: outtune_noise" "$CFG" || { echo "!! $CFG 未设 ot_route"; exit 1; }
grep -qE "^\s*epochs:\s*10000" "$CFG"   || { echo "!! $CFG 的 epochs 不是 10000"; exit 1; }
FREE0=$(df --output=avail -BG /mnt/nvme0n1p1 | tail -1 | tr -dc '0-9')
echo "nvme0n1p1 可用 ${FREE0}G (需 > 150G, 新 ckpt ≈ 142G)"
[ "$FREE0" -gt 150 ] || { echo "!! 空间不足"; exit 1; }

echo "配置       : $CFG (epochs=$(grep -oE 'epochs: [0-9]+' $CFG | head -1 | awk '{print $2}'), ot_route=outtune_noise)"
echo "续训 ckpt  : $CKPT ($(stat -c %s $CKPT) B, $(stat -c %y $CKPT | cut -d. -f1))"
echo "ckpt 目录  : $CKPT2 (继续)"
echo "步数上限    : $STEP_TARGET (绝对; 从 120000 续 -> 实际多训 $((STEP_TARGET-120000)) 步 ≈ 5.0 天)"
echo "日志        : $LOG"

if [ "$STEP_TARGET" -le 120000 ]; then
  echo "!! STEP_TARGET=$STEP_TARGET 不大于当前步数 120000, 等于立刻退出"
  exit 1
fi

# 停掉任何残留训练进程(幂等; 方括号避免匹配自己的命令行)
pkill -9 -f '[t]rain\.py' 2>/dev/null
sleep 3
echo "残留 train.py 进程: $(pgrep -cf '[t]rain\.py' || true)"

export PYTORCH_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7

nohup "$PY/torchrun" --nproc_per_node=7 --master_port=29510 train.py \
  --config "$CFG" --ckpt "$CKPT" --ckpt-dir "$CKPT2" \
  --max-steps "$STEP_TARGET" \
  > "$LOG" 2>&1 < /dev/null &

echo "已启动 (torchrun pid $!)"
sleep 75

echo
echo "=== 校验: rank 数(必须=7) ==="
TP=$(pgrep -f "torchrun.*nproc_per_node=7" | head -1)
NR=$(pgrep -P "$TP" -c 2>/dev/null || echo 0)
echo "torchrun($TP) 子进程数 = $NR"
if [ "$NR" -ne 7 ]; then
  echo "!! 只有 $NR 个 rank —— 换 --master_port 重起, 别带残缺 rank 跑 5 天"
fi
echo "不同 GPU 数 = $(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | sort -u | grep -c .)"

echo
echo "=== 启动日志 ==="
grep -E "续训自|热启动|train [0-9]+|ot_route|epochs" "$LOG" | head -6 || true
echo "--- 最近 4 行 ---"
tail -4 "$LOG"
echo
echo "=== GPU ==="
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
echo
echo "!! 收尾 save_ckpt 写的是 global_step(break 前已 +1), 最终 latest.pt 标号会是 $((STEP_TARGET+1)), 仅标号无影响。"
