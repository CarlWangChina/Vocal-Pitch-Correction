#!/bin/bash
# 只下 noise/data_000036.parquet 的剩余部分: 单连接被镜像限速到 ~35KB/s,
# 改用 6 条并行 Range 请求(实测 206 支持)下尾巴, 再按序拼到已有的部分文件后面。
BASE=https://hf-mirror.com/datasets/humanify/DNS-Noise/resolve/main
D=/home/w-4090/projects/audio_edit/data/DNS-Noise
P=noise/data_000036.parquet
f="$D/$P"
size=$(grep -F "$P " /tmp/dns_files.txt | head -1 | awk '{print $2}')
[ -z "$size" ] && { echo "清单里找不到 $P"; exit 1; }
cur=$(stat -c %s "$f")
echo "cur=$cur size=$size 剩 $(( (size-cur)/1000000 )) MB  $(date +%H:%M:%S)"

N=6
rem=$(( size - cur ))
chunk=$(( rem / N ))
pids=()
for i in $(seq 0 $((N-1))); do
  s=$(( cur + i*chunk ))
  if [ "$i" = "$((N-1))" ]; then e=$(( size - 1 )); else e=$(( cur + (i+1)*chunk - 1 )); fi
  echo "part$i: $s-$e ($(( (e-s+1)/1000000 )) MB)"
  curl -sL -r "$s-$e" --retry 10 --retry-delay 4 --retry-all-errors \
       --connect-timeout 20 --max-time 7200 -o "$f.part$i" "$BASE/$P" &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done

ok=1
for i in $(seq 0 $((N-1))); do
  n=$(stat -c %s "$f.part$i" 2>/dev/null || echo 0)
  s=$(( cur + i*chunk ))
  if [ "$i" = "$((N-1))" ]; then e=$(( size - 1 )); else e=$(( cur + (i+1)*chunk - 1 )); fi
  want=$(( e - s + 1 ))
  echo "part$i 拿到 $n / 期望 $want"
  [ "$n" != "$want" ] && ok=0
done
if [ "$ok" = 1 ]; then
  for i in $(seq 0 $((N-1))); do cat "$f.part$i" >> "$f"; done
  now=$(stat -c %s "$f")
  echo "拼接后 $now / $size"
  if [ "$now" = "$size" ]; then echo "OK 完整"; else echo "STILL SHORT"; fi
  rm -f "$f".part*
else
  echo "有分段没下全, 保留 .part* 可手工续(未拼接)"
fi
echo "==== $(date +%H:%M:%S)"
