#!/usr/bin/env bash
# watch_enhance_ddp.sh — 3 天长跑的监管器: 训练退出就自动续训, 直到达到目标步数。
#
# 为什么要它: NCCL 瞬断/机器抖动会让 torchrun 全体退出, 3 天里没人守着必须自动续。
# 续训用 --resume(还原 optimizer/scheduler/step), best 阈值也从 best.pt 恢复,
# 所以每次重启都严格接续, 不丢进度、不覆盖历史最优。
#
# 终止条件(满足其一):
#   1) latest.pt 的 step >= TARGET_STEPS   —— 正常跑完
#   2) 连续 MAX_CONSEC_FAIL 次启动都在 300s 内退出 —— 认定系统性故障, 停止报警
#   3) 超过 DEADLINE_SEC(默认 3.5 天)      —— 时间兜底
#
# 用法:
#   TARGET_STEPS=450000 nohup bash watch_enhance_ddp.sh > /tmp/enh_watch.log 2>&1 &
set -uo pipefail

R=/home/w-4090/projects/audio_edit
CODE=$R/audio_align_ace_rvq
CKPT_DIR=${CKPT_DIR:-$R/models/audio_align_ace_rvq/ckpts_enhance_ddp}
LOGDIR=${LOGDIR:-$R/logs}
TARGET_STEPS=${TARGET_STEPS:-450000}
MAX_CONSEC_FAIL=${MAX_CONSEC_FAIL:-4}
DEADLINE_SEC=${DEADLINE_SEC:-302400}          # 3.5 天
SLEEP_BETWEEN=${SLEEP_BETWEEN:-60}
PORT=${PORT:-29540}

step_of() {  # 读 latest.pt 里的 step; 读不到打 0
  "$HOME/miniconda3/envs/acestep/bin/python" - "$1" <<'PY'
import sys, torch
try:
    ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
    print(int(ck.get("step", 0)))
except Exception:
    print(0)
PY
}

t0=$(date +%s)
attempt=0
fail_streak=0
while :; do
  now=$(date +%s)
  if [ $((now - t0)) -gt "$DEADLINE_SEC" ]; then
    echo "[watch] $(date '+%F %T') 超过时间兜底 $DEADLINE_SEC s, 停止"
    break
  fi
  latest="$CKPT_DIR/latest.pt"
  cur=$(step_of "$latest")
  if [ "$cur" -ge "$TARGET_STEPS" ]; then
    echo "[watch] $(date '+%F %T') 已达目标步数 $cur >= $TARGET_STEPS, 收工"
    break
  fi

  attempt=$((attempt + 1))
  tag=$(date +%Y%m%d_%H%M%S)
  echo "[watch] $(date '+%F %T') 第 $attempt 次启动 (current step=$cur, target=$TARGET_STEPS)"
  # 前台跑, 退出码和时长都能拿到; 训练内部已 setsid 脱离 ssh, 这里再 nohup 一次无妨
  STEPS="$TARGET_STEPS" PORT="$PORT" RESUME_CKPT="$latest" \
    bash "$CODE/run_enhance_ddp.sh" > /dev/null 2>&1
  # 等这个 run 的进程出现
  sleep 5
  # 跟踪该 run: 日志尾部固定, 用进程存在性判断
  while :; do
    n=$(ps -eo args | grep -c "[e]nhance_timbre.py")
    [ "$n" -eq 0 ] && break
    sleep 60
  done
  new=$(step_of "$latest")
  if [ "$new" -le "$cur" ]; then
    fail_streak=$((fail_streak + 1))
    echo "[watch] $(date '+%F %T') 本次未推进 (step=$new), 连续失败 $fail_streak"
    if [ "$fail_streak" -ge "$MAX_CONSEC_FAIL" ]; then
      echo "[watch] $(date '+%F %T') 连续 $fail_streak 次无推进, 停止(需人工介入)"
      exit 2
    fi
    sleep 120     # 故障后缓一缓再重启(等 GPU/NCCL 状态释放)
  else
    fail_streak=0
    echo "[watch] $(date '+%F %T') 推进: $cur -> $new"
    sleep "$SLEEP_BETWEEN"
  fi
done
echo "[watch] $(date '+%F %T') 监管结束"
