#!/bin/bash
# 全量编码: 8 GPU 分片, 每卡跑 1/8 的 id(ori/timeshift/outtune 三路 -> rvq_codes 追加进 npz)
# 断点续跑: 已有 rvq_codes 的 npz 自动跳过。
cd /home/w-4090/projects/audio_edit/audio_align_ace_rvq

# 停掉任何残留的编码进程(幂等)
pkill -f encode_rvq_codes 2>/dev/null
sleep 1

for i in 0 1 2 3 4 5 6 7; do
  nohup env CUDA_VISIBLE_DEVICES=$i python encode_rvq_codes.py --shard $i --num-shards 8 \
    > encode_shard$i.log 2>&1 < /dev/null &
  echo "launched shard $i (pid $!)"
done

sleep 3
echo "--- running ---"
pgrep -af encode_rvq_codes
