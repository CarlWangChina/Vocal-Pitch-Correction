#!/usr/bin/env bash
# 完整修音管线 x hybrid f0 (crepe 主曲线 + rmvpe 判八度)
#   11 对素材, default 模式, --octave 0 (八度由 f0-mode hybrid 自己处理)
#   8 卡并行, CUDA_VISIBLE_DEVICES 硬隔离, 子进程 </dev/null
set -uo pipefail
ROOT=/data/code/PythonProjects/pitchfix
SRC=/data/nfs/xiaoyu/audio_test_11_input
OUT=/data/nfs/xiaoyu/audio_test_11_hybrid_out
PY=/home/xiaoyu/anaconda3/envs/diffpitcher/bin/python
NPROC=${1:-8}

mkdir -p "$OUT"
cd "$ROOT/pitchfix_service" || exit 1

LIST=$OUT/joblist.txt
: > "$LIST"
for f in "$SRC"/*.m4a; do
  b=$(basename "$f" .m4a)
  case "$b" in *_ref) continue ;; esac
  [ -f "$SRC/${b}_ref.m4a" ] || continue
  echo "$b" >> "$LIST"
done
N=$(wc -l < "$LIST")
echo "[$(date +%H:%M:%S)] $N 对素材, 并发 $NPROC, f0-mode=hybrid"

run_one() {
  local b=$1 phys=$2
  local job="$OUT/${b}__hybrid"
  rm -rf "$job"; mkdir -p "$job/user" "$job/ref"
  cp "$SRC/${b}.m4a" "$job/user/user.m4a"
  cp "$SRC/${b}_ref.m4a" "$job/ref/ref.m4a"
  local t0=$(date +%s)
  CUDA_VISIBLE_DEVICES="$phys" "$PY" -u run_pitchfix_job.py \
      --job-dir "$job" --gate 0 --denoise 1 --multispk 0 \
      --tempo 0 --octave 0 --f0-mode hybrid --gpu 0 \
      < /dev/null > "$job/pipeline.log" 2>&1
  local rc=$?
  local dt=$(( $(date +%s) - t0 ))
  if [ $rc -eq 0 ] && [ -f "$job/result.wav" ]; then
    echo "OK   $b gpu=$phys ${dt}s"
  else
    echo "FAIL $b gpu=$phys rc=$rc ${dt}s"
  fi
}
export -f run_one
export SRC OUT PY

worker() {
  local idx=$1 k=0
  while read -r b; do
    if [ $(( k % NPROC )) -eq "$idx" ]; then
      run_one "$b" "$idx"
    fi
    k=$(( k + 1 ))
  done < "$LIST"
}
export -f worker
export LIST NPROC

for i in $(seq 0 $(( NPROC - 1 ))); do
  worker "$i" > "$OUT/worker_$i.log" 2>&1 &
done
wait
echo "[$(date +%H:%M:%S)] 全部完成"
grep -h -E "^(OK|FAIL)" "$OUT"/worker_*.log | sort > "$OUT/summary.txt"
cat "$OUT/summary.txt"
