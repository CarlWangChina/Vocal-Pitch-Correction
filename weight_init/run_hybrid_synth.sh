#!/usr/bin/env bash
# 8 卡并行跑 hybrid_synth: 每个 GPU 一个 worker, 硬隔离 CUDA_VISIBLE_DEVICES
set -uo pipefail
N=${1:-8}
W=/data/code/PythonProjects/pitchfix/weight_init
PY=/home/xiaoyu/anaconda3/envs/diffpitcher/bin/python
SRC=/data/nfs/xiaoyu/audio_test_11_input
OUT=/data/nfs/xiaoyu/hybrid_synth
LIST=/tmp/hybrid_list.txt
mkdir -p $OUT
ls $SRC/*.m4a | sort > $LIST
echo "total $(wc -l < $LIST) files, $N workers"

worker() {
  local gpu=$1
  local n=$2
  local i=0
  while read -r f; do
    if [ $((i % n)) -eq "$gpu" ]; then
      CUDA_VISIBLE_DEVICES=$gpu $PY -u $W/synth_hybrid.py "$OUT" 0 "$f" \
        >> $OUT/log_$gpu.txt 2>&1 < /dev/null || echo "FAIL $f" >> $OUT/fail.txt
    fi
    i=$((i+1))
  done < "$LIST"
}

for g in $(seq 0 $((N-1))); do
  worker $g $N &
done
wait
echo "DONE $(ls $OUT/*__hybrid.wav 2>/dev/null | wc -l) hybrid wavs"
