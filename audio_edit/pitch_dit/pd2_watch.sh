#!/usr/bin/env bash
# batch2 看门狗: CPU 制备 < ND 且无 prep 进程 → 重拉 24w；pair < ND 且 enc < 4 → 重拉 7 卡 enc。
# 常驻 screen: screen -dmS pd2_wd bash pd2_watch.sh
set -u
BASE=/data/nfs/xiaoyu/audio_edit/pitch_dit
DATA=/data/nfs/xiaoyu/audio_edit/pitch_dit_data/batch2
LIST=/data/nfs/xiaoyu/audio_edit/pitch_dit_data/batch2_wavs.txt
LOG=/data/nfs/xiaoyu/audio_edit/pitch_dit_data/pd2_watchdog.log
ND=5130
GPU_LIST="1 2 3 4 5 6 7"

n_prep() { local n; n=$(pgrep -fc "prepare_song.py" 2>/dev/null || true); echo "${n:-0}" | head -1; }
n_enc()  { local n; n=$(pgrep -fc "preencode_song.py" 2>/dev/null || true); echo "${n:-0}" | head -1; }
log() { echo "$(date '+%m-%d %H:%M:%S') $*" >> "$LOG"; }

while true; do
  CONF=$(find "$DATA" -maxdepth 2 -name conf.npy 2>/dev/null | wc -l)
  PAIR=$(find "$DATA" -maxdepth 2 -name pair.npz 2>/dev/null | wc -l)
  NP=$(n_prep); NE=$(n_enc)

  if [ "$CONF" -lt "$ND" ] && [ "$NP" -lt 5 ]; then
    log "PREP down conf=$CONF -> restart 24w"
    screen -dmS pd2_prep bash -c "bash $BASE/engine/scripts/prepare_batch.sh $LIST $DATA 24 > /tmp/pd2_prep.log 2>&1"
    sleep 5
  fi
  if [ "$PAIR" -lt "$CONF" ] && [ "$NE" -lt 4 ]; then
    log "ENC down pair=$PAIR conf=$CONF -> restart 7gpu"
    idx=0
    for g in $GPU_LIST; do
      screen -dmS pd2_enc_$g bash -c "bash $BASE/engine/scripts/preencode_batch.sh $DATA $g 1 7 $idx >> /tmp/pd2_enc_$g.log 2>&1"
      idx=$((idx+1))
      sleep 3
    done
  fi
  log "tick conf=$CONF pair=$PAIR prep=$NP enc=$NE"
  sleep 600
done
