#!/usr/bin/env bash
# GPU preencode 批处理 v2: 轮次式 — 每轮扫一次就绪列表(四件套齐+无 pair.npz), xargs -P 并发编码。
# 用法: bash preencode_batch.sh <work_dir> <gpu_id> [conc] [ngpu] [shard]
# shard 默认=gpu_id；腾卡后 GPU 号可能从 1 起（分片余数 0..ngpu-1），必须显式给 shard
set -u
WORK="$1"; GPU="$2"; CONC="${3:-1}"; NGPU="${4:-8}"; SHARD="${5:-$GPU}"
PY=/home/xiaoyu/anaconda3/envs/diffpitcher/bin/python
SCRIPT="$(cd "$(dirname "$0")" && pwd)/preencode_song.py"
FAILLOG="$WORK/.preencode_fail_${GPU}.log"
export CUDA_VISIBLE_DEVICES="$GPU"

encode_one() {
  d="$1"
  stem="$(basename "$d")"
  tail_num="$(echo "$stem" | grep -oE "[0-9]+$")"
  if [ -n "$tail_num" ] && [ $((tail_num % NGPU)) -ne "$SHARD" ]; then return 0; fi
  if ! $PY "$SCRIPT" --work "$WORK" --stem "$stem" >> "$FAILLOG" 2>&1; then
    echo "FAIL $stem" >> "$FAILLOG"
  fi
}
export -f encode_one 2>/dev/null || true
export WORK PY SCRIPT FAILLOG NGPU GPU SHARD

while true; do
  LIST=$(mktemp /tmp/preq_g${GPU}_XXXX.txt)
  for d in "$WORK"/*/; do
    [ -f "$d/pair.npz" ] && continue
    ok=1
    for f in ori48k.wav flat48k.wav f0.npy conf.npy; do
      [ -f "$d/$f" ] || { ok=0; break; }
    done
    [ "$ok" = "1" ] && echo "$d" >> "$LIST"
  done
  TOTAL=$(wc -l < "$LIST")
  if [ "$TOTAL" = "0" ]; then
    # 无就绪任务: 若全部完成则退出, 否则等 CPU 制备
    NP=$(find "$WORK" -maxdepth 2 -name pair.npz 2>/dev/null | wc -l)
    ND=$(ls -d "$WORK"/*/ 2>/dev/null | wc -l)
    if [ "$ND" -gt 0 ] && [ "$NP" -ge "$ND" ]; then
      echo "ALL_PREENCODED $NP" >> "$FAILLOG"; rm -f "$LIST"; break
    fi
    rm -f "$LIST"; sleep 120; continue
  fi
  # 本轮: 每歌独立处理, CONC 并发
  while read -r d; do
    echo "$d"
  done < "$LIST" | xargs -P "$CONC" -I{} bash -c '"$@"' _ encode_one {}
  rm -f "$LIST"
done
