#!/usr/bin/env bash
# pitch_dit 三线看门狗 v3: 训练掉线自动从 latest.pt 续训；制备/preencode 未齐自动拉起。
# 常驻 screen（nohup 在 p40 会被杀，screen 实测不会被杀）。
#
# 参数全在 $BASE/.watchdog_state（启动时若文件不存在则写默认值）:
#   CFG=configs/pitchdit_b12.yaml      # 训练 config
#   RUN=pitchdit_b12                   # run 目录名（runs/$RUN）
#   NPROC=7                            # GPU 张数
#   CVD=1,2,3,4,5,6,7                  # CUDA_VISIBLE_DEVICES（空=不设）
#   NDATA=10598                        # 数据齐线
# 运行中改 state 文件, 下一 tick 生效。
set -u
ulimit -n 65536 2>/dev/null || true   # 7rank x 8worker NFS fd 超 1024 会 Too many open files
BASE=/data/nfs/xiaoyu/audio_edit/pitch_dit
DATA=/data/nfs/xiaoyu/audio_edit/pitch_dit_data/batch12
LIST=/data/nfs/xiaoyu/audio_edit/pitch_dit_data/batch12_wavs.txt
PY=/home/xiaoyu/anaconda3/envs/diffpitcher/bin/python
LOG=/data/nfs/xiaoyu/audio_edit/pitch_dit_data/watchdog.log
STATE="$BASE/.watchdog_state"

# 默认值（state 里已有则覆盖）
CFG="configs/pitchdit_b12.yaml"; RUN="pitchdit_b12"
NPROC="7"; CVD="1,2,3,4,5,6,7"; NDATA="10598"
if [ ! -s "$STATE" ]; then
  { echo "CFG=$CFG"; echo "RUN=$RUN"; echo "NPROC=$NPROC"; echo "CVD=$CVD"; echo "NDATA=$NDATA"; } > "$STATE"
fi
load_state() {
  CFG_N=$(grep -oP '(?<=^CFG=).*' "$STATE" 2>/dev/null || true)
  RUN_N=$(grep -oP '(?<=^RUN=).*' "$STATE" 2>/dev/null || true)
  NP_N=$(grep -oP '(?<=^NPROC=).*' "$STATE" 2>/dev/null || true)
  CV_N=$(grep -oP '(?<=^CVD=).*' "$STATE" 2>/dev/null || true)
  ND_N=$(grep -oP '(?<=^NDATA=).*' "$STATE" 2>/dev/null || true)
  [ -n "${CFG_N:-}" ] && CFG="$CFG_N"
  [ -n "${RUN_N:-}" ] && RUN="$RUN_N"
  [ -n "${NP_N:-}" ] && NPROC="$NP_N"
  [ -n "${CV_N:-}" ] && CVD="$CV_N"
  [ -n "${ND_N:-}" ] && NDATA="$ND_N"
}
load_state

log() { echo "$(date '+%m-%d %H:%M:%S') $*" >> "$LOG"; }

# 训练判活: torchrun 父进程 + train.log 20 分钟新鲜度（pgrep 数 rank/dataloader 不准）
n_train()  { local n; n=$(pgrep -fc "m torch[.]distributed[.]run --nproc_per_node" 2>/dev/null || true); echo "${n:-0}" | head -1; }
n_prep()   { local n; n=$(pgrep -fc "prepare_[s]ong.py" 2>/dev/null || true); echo "${n:-0}" | head -1; }
n_penc()   { local n; n=$(pgrep -fc "preencode_[s]ong.py" 2>/dev/null || true); echo "${n:-0}" | head -1; }

start_train() {
  local latest
  latest=$(ls -t "$BASE/engine/runs/$RUN/latest.pt" 2>/dev/null | head -1)
  cd "$BASE/engine" || return 1
  local cvd_args=()
  [ -n "$CVD" ] && cvd_args=(env CUDA_VISIBLE_DEVICES="$CVD")
  if [ -n "$latest" ] && [ -f "$latest" ]; then
    log "TRAIN down -> resume $latest ($CFG nproc=$NPROC cvd=$CVD)"
    nohup "${cvd_args[@]}" "$PY" -m torch.distributed.run \
      --nproc_per_node="$NPROC" -m pitchdit.train \
      --config "$CFG" --resume-from "$latest" >> "/tmp/train_wd_$RUN.out" 2>&1 < /dev/null &
  else
    log "TRAIN down -> fresh start ($CFG nproc=$NPROC cvd=$CVD)"
    nohup "${cvd_args[@]}" "$PY" -m torch.distributed.run \
      --nproc_per_node="$NPROC" -m pitchdit.train \
      --config "$CFG" >> "/tmp/train_wd_$RUN.out" 2>&1 < /dev/null &
  fi
}

while true; do
  load_state

  TL="$BASE/engine/runs/$RUN/train.log"
  STALE=0; AGE=0
  if [ -f "$TL" ]; then
    AGE=$(( $(date +%s) - $(stat -c %Y "$TL") ))
    [ "$AGE" -gt 1200 ] && STALE=1
  fi
  if [ "$(n_train)" -lt 1 ] || [ "$STALE" -eq 1 ]; then
    [ "$STALE" -eq 1 ] && { log "TRAIN stale ${AGE}s -> kill+resume"; pkill -f "m torch[.]distributed[.]run"; sleep 8; }
    start_train
  fi

  NC=$(ls -d "$DATA"/*/conf.npy 2>/dev/null | wc -l)   # ls 跟随软链(旧 find 不跟随->误判 0)
  if [ "$NC" -lt "$NDATA" ] && [ "$(n_prep)" -lt 5 ]; then
    log "PREP down (conf=$NC) -> restart 20w"
    nohup bash "$BASE/engine/scripts/prepare_batch.sh" "$LIST" "$DATA" 20 \
      >> /tmp/prepare_wd.log 2>&1 < /dev/null &
  fi

  NP=$(ls -d "$DATA"/*/pair.npz 2>/dev/null | wc -l)
  if [ "$NP" -lt "$NC" ] && [ "$(n_penc)" -lt 4 ]; then
    log "PREENC down (pair=$NP conf=$NC) -> restart ${NPROC}gpu"
    idx=0
    for g in $(echo "$CVD" | tr ',' ' '); do
      nohup bash "$BASE/engine/scripts/preencode_batch.sh" "$DATA" "$g" 1 "$NPROC" "$idx" \
        >> /tmp/preencode_wd_g$g.log 2>&1 < /dev/null &
      idx=$((idx+1))
    done
  fi

  log "tick cfg=$CFG run=$RUN nproc=$NPROC conf=$NC pair=$NP train=$(n_train) prep=$(n_prep) penc=$(n_penc)"
  sleep 600
done
