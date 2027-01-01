#!/bin/bash
# 把 audio_outtune_noise 处理成训练需要的全部向量(缓存到 cache/outtune_noise)。
#
# 三步, 顺序不能换:
#   1) preprocess_align.py --datasets outtune_noise   -> ppg(1280) vec(256) f0 pd
#   2) add_align_mel.py   --datasets outtune_noise    -> mel(100) @100Hz
#   3) encode_rvq_codes.py --datasets outtune_noise   -> rvq_codes(16,T)
#
# 空间: cache 盘只剩 ~8G, 必须先删 cache/outtune(838G) 再跑。新产物 ≈ 750G。
# 每一步都默认 --skip-existing(断点续跑), 中断后原样重跑即可。
set -uo pipefail

ROOT=/home/w-4090/projects/audio_edit
PRE=$ROOT/script/data_preprocess/audio_align
ENC=$ROOT/audio_align_ace_rvq
PY_ACESTEP=/home/w-4090/miniconda3/envs/acestep/bin/python
PY_AUDIOEDIT=/home/w-4090/miniconda3/envs/audio_edit/bin/python

echo "############ 0) 空间检查 ############"
df -h /mnt/nvme1n1 | tail -1
if [ -d "$ROOT/data/cache/outtune" ]; then
  echo "!! cache/outtune 还在。先确认训练已停并删除: rm -rf $ROOT/data/cache/outtune"
  exit 1
fi
FREE=$(df --output=avail -BG /mnt/nvme1n1 | tail -1 | tr -dc '0-9')
echo "nvme1n1 可用 ${FREE}G (需 > 800G)"
[ "$FREE" -gt 800 ] || { echo "!! 空间不足"; exit 1; }

echo
echo "############ 1) 抽 ppg/vec/f0/pd (audio_edit env, 7 卡) ############"
cd "$PRE"
# 必须显式指定 ids_complete.txt(15894 个): 默认的 ids.txt 有 23875 个, 会多建一倍
# 数据(~1.1T)且磁盘放不下。
IDLIST=$ROOT/data/cache/ids_complete.txt
[ -f "$IDLIST" ] || { echo "!! 缺 $IDLIST"; exit 1; }
echo "id 列表: $IDLIST ($(wc -l < "$IDLIST") 个)"
NCPU=$(nproc)
export ALIGN_NUM_THREADS=$(( NCPU * 7 / 8 / 7 > 2 ? NCPU * 7 / 8 / 7 : 2 ))
bash run_preprocess_align.sh "outtune_noise" "1,2,3,4,5,6,7" "--id-list $IDLIST" || {
  echo "!! 预处理有 shard 失败, 先看 /tmp/align_prep_outtune_noise_gpu*.log"; exit 1; }

echo
echo "############ 2) 补 log-mel (CPU, 32 分片) ############"
cd "$PRE"
for i in $(seq 0 31); do
  nohup env ALIGN_NUM_THREADS=2 "$PY_AUDIOEDIT" add_align_mel.py \
      --datasets outtune_noise --shard "$i" --num-shards 32 \
      > "/tmp/add_mel_noise_$i.log" 2>&1 &
done
wait
grep -h "结束:" /tmp/add_mel_noise_*.log | tail -3
FAIL=$(grep -l "失败 [1-9]" /tmp/add_mel_noise_*.log | wc -l)
echo "有失败的 shard 数: $FAIL"

echo
echo "############ 3) 编 RVQ 码 (acestep env, 8 卡) ############"
cd "$ENC"
pkill -f encode_rvq_codes 2>/dev/null; sleep 1
for i in 0 1 2 3 4 5 6 7; do
  nohup env CUDA_VISIBLE_DEVICES=$i "$PY_ACESTEP" encode_rvq_codes.py \
      --shard $i --num-shards 8 --datasets outtune_noise \
      > "encode_noise_shard$i.log" 2>&1 &
done
wait
echo "--- 各 shard 结果 ---"
for f in encode_noise_shard*.log; do
  printf "%-26s %s\n" "$f" "$(grep -oE '结束: 完成 [0-9]+, 跳过 [0-9]+, 失败 [0-9]+' "$f" | tail -1)"
done

echo
echo "############ 4) 产物校验 ############"
"$PY_ACESTEP" "$ROOT/audio_align_ace_rvq/phase3_precheck.py"
