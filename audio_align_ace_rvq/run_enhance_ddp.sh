#!/usr/bin/env bash
# run_enhance_ddp.sh — 音色增强(对比)训练, **8 卡 DDP 单模型**版本。
#
# 与 run_enhance_timbre.sh 的区别: 那份是单卡; 这份用 torchrun 起 8 进程, 一个模型,
# 梯度 all-reduce —— 跨卡是"一个大 batch", 不是 8 个互不相干的 run。
#
# 数据/口径同 phase4:
#   ts 槽 cache = timeshift_svc(换音色), ot 槽 = outtune
#   pos = data/audio_outtune(跑调, 同歌手)  neg = data/audio_timeshift_svc(换过音色)
#   ori 诊断 = data/audio_ori_old(m4a/mp3 混放, 按扩展名定位)
#   方向已实测(probe_enh_neg.py): gap=+0.6046, gap>0 100%, z=+17.32 —— 轴成立
#
# 起始模型: ckpts_phase3/latest.pt (step 193001), 即"从之前的模型热启动"。
# 模型/日志/CSV 三处独立保存(ckpts_enhance_ddp / logs / loss_curve_*.csv)。
#
# 长跑(数天)口径:
#   - --steps 是绝对目标步数; RESUME_CKPT 非空 => --resume, 从该 ckpt 还原
#     optimizer/scheduler/step 接着跑(LR 按其余弦位置继续)
#   - ckpt 只维护 latest.pt + best.pt(验证 gap 新高); 编号 ckpt 默认关
#     (3 天 ~45 万步, 每 500 步一个 1.9GB 编号 ckpt = ~1.7TB, 会撑爆磁盘)
#   - CSV 是 append 模式, 续训自动接上; [baseline] 诊断在 resume 时跳过
#
# 用法:
#   NPROC=8 STEPS=2000 bash run_enhance_ddp.sh                       # 新开
#   NPROC=8 STEPS=450000 RESUME_CKPT=$R/models/.../latest.pt bash run_enhance_ddp.sh  # 续训
# 环境变量: NPROC STEPS BATCH LR GPU_LIST CKPT CKPT_DIR RESUME_CKPT TAG WORKERS SPAN
#           LOSS_MODE SAVE_EVERY EVAL_EVERY NUMBERED_EVERY BASELINE PORT LOGDIR
set -euo pipefail

R=/home/w-4090/projects/audio_edit
CODE=$R/audio_align_ace_rvq
CONDA=/home/w-4090/miniconda3/etc/profile.d/conda.sh
TORCHRUN=/home/w-4090/miniconda3/envs/acestep/bin/torchrun

NPROC=${NPROC:-8}
STEPS=${STEPS:-2000}
BATCH=${BATCH:-1}                 # 每卡 batch; 有效 batch = BATCH * NPROC
LR=${LR:-5e-5}
CKPT=${CKPT:-$R/models/audio_align_ace_rvq/ckpts_phase3/latest.pt}
CKPT_DIR=${CKPT_DIR:-$R/models/audio_align_ace_rvq/ckpts_enhance_ddp}
LOGDIR=${LOGDIR:-$R/logs}
RESUME_CKPT=${RESUME_CKPT:-}      # 非空 => --resume(从该文件还原 optimizer/scheduler/step)
GPU_LIST=${GPU_LIST:-0,1,2,3,4,5,6,7}
WORKERS=${WORKERS:-6}
SPAN=${SPAN:-250}
LOSS_MODE=${LOSS_MODE:-rank}
SAVE_EVERY=${SAVE_EVERY:-500}
EVAL_EVERY=${EVAL_EVERY:-500}
NUMBERED_EVERY=${NUMBERED_EVERY:-0}
BASELINE=${BASELINE:-300}
PORT=${PORT:-29520}
TAG=${TAG:-$(date +%Y%m%d_%H%M%S)}

mkdir -p "$CKPT_DIR" "$LOGDIR"
LOG=$LOGDIR/enhance_timbre_ddp_$TAG.log
CSV=$CKPT_DIR/loss_curve_enhance_ddp_$TAG.csv

source "$CONDA"
conda activate acestep
cd "$CODE"

RESUME_ARGS=()
if [ -n "$RESUME_CKPT" ]; then
  RESUME_ARGS+=(--resume --ckpt "$RESUME_CKPT")
fi

echo "=== 增强训练(8卡DDP)启动 $(date '+%F %H:%M:%S') ==="
echo "  起始 ckpt : $CKPT${RESUME_CKPT:+ (resume 源: $RESUME_CKPT)}"
echo "  ckpt 输出 : $CKPT_DIR   (latest.pt + best.pt; numbered_every=$NUMBERED_EVERY)"
echo "  日志      : $LOG"
echo "  loss CSV  : $CSV"
echo "  卡/进程   : $NPROC (CUDA_VISIBLE_DEVICES=$GPU_LIST)   有效 batch=$((BATCH*NPROC))"
echo "  目标步数/卡批/lr: $STEPS / $BATCH / $LR   span=${SPAN}帧  loss_mode=$LOSS_MODE"

# setsid + 全 stdio 重定向: 完全脱离本次 ssh 会话, 断开后训练继续。
CUDA_VISIBLE_DEVICES=$GPU_LIST PYTORCH_ALLOC_CONF=expandable_segments:True \
setsid "$TORCHRUN" --nproc_per_node="$NPROC" --master_port="$PORT" \
  enhance_timbre.py \
  --dist \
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
  --numbered-every "$NUMBERED_EVERY" \
  --loss-csv "$CSV" \
  "${RESUME_ARGS[@]}" \
  > "$LOG" 2>&1 &
echo "PID=$!"
echo "  (已脱离, tail -f $LOG 跟进度)"
