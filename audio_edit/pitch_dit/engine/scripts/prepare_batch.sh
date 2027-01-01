#!/usr/bin/env bash
# CPU 拍平批处理: 32 workers xargs 并行调用 prepare_song.py（幂等, 可重跑续传）。
# 用法: bash prepare_batch.sh <wav_list.txt> <out_dir> [nproc]
set -u
LIST="$1"; OUT="$2"; NP="${3:-28}"
export NUMBA_CACHE_DIR=/data/nfs/xiaoyu/audio_edit/.numba_cache
PY=/home/xiaoyu/anaconda3/envs/diffpitcher/bin/python
SCRIPT="$(cd "$(dirname "$0")" && pwd)/prepare_song.py"

export PY SCRIPT OUT
run_one() {
  w="$1"
  # 不同歌手桶可能重名 stem: 用桶内相对路径做目录名 (vocals_3/<bucket>/<sub>/<id>.wav → bucket_sub_id)
  rel="${w#/data/nfs/vocals_3/}"
  sid="$(echo "$rel" | sed "s/\.wav$//; s#/#_#g")"
  if [ -f "$OUT/$sid/conf.npy" ]; then exit 0; fi
  "$PY" "$SCRIPT" --in-wav "$w" --out-dir "$OUT" > /dev/null 2>&1
}
export -f run_one

mkdir -p "$OUT"
xargs -a "$LIST" -P "$NP" -I{} bash -c 'run_one "$@"' _ {}
echo BATCH_CPU_DONE
