#!/usr/bin/env bash
# 11 对素材 x 8 卡: 只重跑 synth, 复用已有 work (ts_map/ppg/spk 都在)
set -uo pipefail
W=/data/code/PythonProjects/pitchfix/weight_init
PY=/home/xiaoyu/anaconda3/envs/diffpitcher/bin/python
BASE=/data/nfs/xiaoyu/audio_test_11_oct_out
OUT=/data/nfs/xiaoyu/hybrid_tune
LIST=/tmp/tune_list.txt
mkdir -p $OUT
# 只取 default 模式(与线上默认一致), 去掉 __oct_tempo
ls -d $BASE/*__oct_default/work | sort > $LIST
echo "total $(wc -l < $LIST) works"

worker() {
  local gpu=$1 n=$2 i=0 d name
  while read -r d; do
    if [ $((i % n)) -eq "$gpu" ]; then
      name=$(basename $(dirname "$d"))
      CUDA_VISIBLE_DEVICES=$gpu $PY -u $W/synth_hybrid_tune.py 0 "$d" \
        > $OUT/log_${name}.txt 2>&1 < /dev/null
      if [ $? -eq 0 ]; then
        for v in crepe rmvpe hybrid; do
          cp "$d/tune__$v.wav" "$OUT/${name}__$v.wav" 2>/dev/null
        done
        cp "$d/tune_f0stats.json" "$OUT/${name}__f0stats.json" 2>/dev/null
      else
        echo "FAIL $name" >> $OUT/fail.txt
      fi
    fi
    i=$((i+1))
  done < "$LIST"
}

for g in $(seq 0 7); do worker $g 8 & done
wait
echo "DONE crepe=$(ls $OUT/*__crepe.wav 2>/dev/null | wc -l) rmvpe=$(ls $OUT/*__rmvpe.wav 2>/dev/null | wc -l) hybrid=$(ls $OUT/*__hybrid.wav 2>/dev/null | wc -l)"
