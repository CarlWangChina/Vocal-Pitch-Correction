#!/usr/bin/env bash
# run_enhance_timbre.sh — 音色增强(对比)训练: 拉近 outtune 音色、推远 timeshift_svc 音色。
#
# 数据/口径(2026-10-11, phase4 数据就绪后):
#   ts 槽 cache = timeshift_svc (时间偏移 + 换成别人音色)
#   ot 槽 cache = outtune
#   正样本音色(pos) = data/audio_outtune            (跑调, 同歌手) —— 要更接近
#   负样本音色(neg) = data/audio_timeshift_svc      (换过音色)     —— 要更远离
#   ori 诊断        = data/audio_ori_old            (混 m4a/mp3, 脚本自动找扩展名)
#
# 方向已实测(probe_enh_neg.py, n=300, 10s 目标窗):
#   neg = timeshift_svc: gap = cos(ori,pos)-cos(ori,neg) = +0.6046, gap>0 100.0%, z=+17.32
#     (对比旧 md5 时代 neg = audio_timeshift: -0.0086 / 26% —— 那条是 README 警告的负方向;
#      换成换音色的 timeshift_svc 后音色轴 100% 干净, 这正是 phase4 数据构造的目的)
#
# 起始模型: 从前一模型热启动 = phase3 的 latest.pt (global_step 193001)。
# 模型与日志单独保存: ckpt 落 ckpts_enhance/, 日志落 logs/enhance_timbre_*.log, loss 落 CSV。
#
# 用法:
#   ssh mei_4090_server_112 'bash /home/w-4090/projects/audio_edit/audio_align_ace_rvq/run_enhance_timbre.sh'
# 默认不前台阻塞: 用 nohup, 日志见 LOG。
set -euo pipefail

R=/home/w-4090/projects/audio_edit
CODE=$R/audio_align_ace_rvq
CONDA=/home/w-4090/miniconda3/etc/profile.d/conda.sh

CKPT=${CKPT:-$R/models/audio_align_ace_rvq/ckpts_phase3/latest.pt}
CKPT_DIR=${CKPT_DIR:-$R/models/audio_align_ace_rvq/ckpts_enhance}
LOGDIR=${LOGDIR:-$R/logs}
STEPS=${STEPS:-2000}
BATCH=${BATCH:-1}
LR=${LR:-5e-5}
GPU=${GPU:-0}
WORKERS=${WORKERS:-8}
SPAN=${SPAN:-250}
SAVE_EVERY=${SAVE_EVERY:-500}
EVAL_EVERY=${EVAL_EVERY:-200}
LOSS_MODE=${LOSS_MODE:-rank}          # rank|abs (rank 已实测未饱和, 见下方方向说明)
BASELINE=${BASELINE:-300}
TAG=${TAG:-$(date +%Y%m%d_%H%M%S)}

mkdir -p "$CKPT_DIR" "$LOGDIR"
LOG=$LOGDIR/enhance_timbre_$TAG.log
CSV=$CKPT_DIR/loss_curve_enhance_$TAG.csv

# 单卡跑(本脚本自带 VAE 解码 + 反向, 不需要 torchrun)。GPU 用 CUDA_VISIBLE_DEVICES 指定。
source "$CONDA"
conda activate acestep
cd "$CODE"

echo "=== 增强训练启动 $(date '+%F %H:%M:%S') ==="
echo "  起始 ckpt : $CKPT"
echo "  ckpt 输出 : $CKPT_DIR"
echo "  日志      : $LOG"
echo "  loss CSV  : $CSV"
echo "  步数/批/lr: $STEPS / $BATCH / $LR   GPU=$GPU  span=${SPAN}帧  loss_mode=$LOSS_MODE"

# setsid + 重定向全部 stdio: 完全脱离本次 ssh 会话, ssh 断开后训练继续。
CUDA_VISIBLE_DEVICES=$GPU setsid python -u enhance_timbre.py \
  --config config_phase4.yaml \
  --ckpt "$CKPT" \
  --ckpt-dir "$CKPT_DIR" \
  --steps "$STEPS" --batch-size "$BATCH" --lr "$LR" --workers "$WORKERS" \
  --loss-mode "$LOSS_MODE" \
  --pos-dir data/audio_outtune \
  --neg-dir data/audio_timeshift_svc \
  --ori-dir data/audio_ori_old \
  --timbre-span-frames "$SPAN" \
  --baseline-samples "$BASELINE" \
  --save-every "$SAVE_EVERY" --eval-every "$EVAL_EVERY" \
  --loss-csv "$CSV" \
  > "$LOG" 2>&1 &
echo "PID=$!"
echo "  (nohup 已脱离, 用 tail -f $LOG 跟进度)"
