#!/bin/bash
# phase 3: 在加噪数据(audio_outtune_noise)上从 phase 2 的 ckpt 续训。
#
# 配置用 **config_phase3.yaml**(不改动 config.yaml) —— 这样 config.yaml 永远保持
# phase 2 的可跑状态, 万一有进程按旧配置重启也不会崩。
#
# 前置(缺一即退出):
#   1) data/audio_outtune_noise/*.m4a 覆盖 ids_complete 全部 15894 个 id
#   2) cache/outtune_noise/*.npz 具备 ppg/vec/f0/pd/mel/rvq_codes 全部键
#   3) cache/outtune 已删除(腾空间)
#
# 续训用 --ckpt(非 --warm-start), 完整恢复 model+optimizer+scheduler。
#
# ---- 两个已由用户拍板的决定(2026-09-29) ----
#   * LR: 接受余弦重启 —— epochs 5000->10000 使 total_steps 115000->230000, 续训首步
#     lr 从 1e-6 跳回 ~1.01e-4 并重新下降(用户要的 "1.03e-4 重新开始降")。
#   * 步数: 只多训 5000 步(不是跑到 230000)。用 **绝对步数上限** 表达:
#     --max-steps $STEP_TARGET, STEP_TARGET = phase2 结束步数(115000) + 5000 = 120000。
#     这样既保住 epochs=10000 带来的 LR 重启, 又只花 ~5000 步的机时。
set -uo pipefail

cd /home/w-4090/projects/audio_edit/audio_align_ace_rvq || exit 1

R=/home/w-4090/projects/audio_edit
PY=/home/w-4090/miniconda3/envs/acestep/bin
CFG=config_phase3.yaml
CKPT=$R/models/audio_align_ace_rvq/ckpts_phase2/latest.pt
CKPT2=$R/models/audio_align_ace_rvq/ckpts_phase3
LOG=train_phase3.log

# 续训的绝对步数上限(不是相对步数): phase 2 跑满 5000 epoch = 115000 步, 再多训 5000 步。
STEP_TARGET=${STEP_TARGET:-120000}

echo "=== phase 3 启动前检查 ==="
[ -f "$CFG" ]  || { echo "!! 缺 $CFG"; exit 1; }
[ -f "$CKPT" ] || { echo "!! 缺续训 ckpt: $CKPT"; exit 1; }
[ -d "$R/data/cache/outtune_noise" ] || { echo "!! 缺 cache/outtune_noise, 先跑 §4 预处理"; exit 1; }
grep -q "ot_route: outtune_noise" "$CFG" || { echo "!! $CFG 未设 ot_route"; exit 1; }
grep -qE "^\s*epochs:\s*10000" "$CFG"   || { echo "!! $CFG 的 epochs 不是 10000"; exit 1; }
[ -d "$R/data/cache/outtune" ] && echo "!! 警告: cache/outtune 还在(打算删的话先删)"

echo "配置       : $CFG (epochs=$(grep -oE 'epochs: [0-9]+' $CFG | head -1 | awk '{print $2}'))"
echo "续训 ckpt  : $CKPT ($(stat -c %s $CKPT) B, $(stat -c %y $CKPT | cut -d. -f1))"
echo "新 ckpt 目录: $CKPT2"
echo "步数上限    : $STEP_TARGET (绝对步数; phase 2 结束于 115000 -> 实际多训 $((STEP_TARGET-115000)) 步)"
echo "训练 id 数  : $(wc -l < $R/data/cache/ids_complete.txt)"

if [ "$STEP_TARGET" -le 115000 ]; then
  echo "!! STEP_TARGET=$STEP_TARGET 不大于 phase 2 的结束步数 115000, 等于立刻退出"
  exit 1
fi

# 停掉任何残留训练进程(幂等)。worker 的 cmdline 是裸 train.py, 用 'train\.py' 匹配;
# 方括号避免 pkill 匹配到自己的命令行。
pkill -9 -f '[t]rain\.py' 2>/dev/null
sleep 3
echo "残留 train.py 进程: $(pgrep -cf '[t]rain\.py' || true)"

mkdir -p "$CKPT2"
export PYTORCH_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7

nohup "$PY/torchrun" --nproc_per_node=7 --master_port=29510 train.py \
  --config "$CFG" --ckpt "$CKPT" --ckpt-dir "$CKPT2" \
  --max-steps "$STEP_TARGET" \
  > "$LOG" 2>&1 < /dev/null &

echo "已启动 phase 3 (pid $!)"
sleep 60
echo "--- 校验 ---"
pgrep -af '[t]rain\.py' | head -5
echo "--- 启动日志 ---"
grep -E "续训自|热启动|train [0-9]+|ot_route|epochs" "$LOG" | head -8 || true
echo "--- 最近 5 行 ---"
tail -5 "$LOG"
echo
echo "--- 7 卡是否都真的在算 ---"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
echo
echo "!! 注意: 收尾那次 save_ckpt 写的是 global_step(在 break 前已 +1), 所以"
echo "!! latest.pt 里的 step 标号会是 $((STEP_TARGET+1)) 而不是 $STEP_TARGET —— 仅是标号, 无功能影响。"
