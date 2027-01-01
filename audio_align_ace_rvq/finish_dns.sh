#!/bin/bash
# 收尾 noise/data_000036.parquet: 前 6 段里有 3 段已下完, 剩下 3 段各再拆成 2 条
# Range 流(镜像单流只有 ~33KB/s, 多流才跑得动), 下完按字节序拼装 + sha256 校验。
BASE=https://hf-mirror.com/datasets/humanify/DNS-Noise/resolve/main
D=/home/w-4090/projects/audio_edit/data/DNS-Noise
P=noise/data_000036.parquet
f="$D/$P"
size=424963996
cur=129916928      # 前缀(脚本外已下好的部分)字节数, 与 fetch_dns_tail.sh 的切分一致
N=6
pids=(); exp=(); order=()
rem=$(( size - cur )); chunk=$(( rem / N ))
echo "前缀 $cur / 总 $size  $(date +%H:%M:%S)"

for i in $(seq 0 $((N-1))); do
  s=$(( cur + i*chunk ))
  if [ "$i" = "$((N-1))" ]; then e=$(( size - 1 )); else e=$(( cur + (i+1)*chunk - 1 )); fi
  want=$(( e - s + 1 ))
  have=$(stat -c %s "$f.part$i" 2>/dev/null || echo 0)
  [ "$have" -gt "$want" ] && have=$want
  exp+=("$f.part$i $want"); order+=("$f.part$i")
  left=$(( want - have ))
  if [ "$left" -le 0 ]; then echo "part$i 已完整"; continue; fi
  m=2
  [ "$left" -le 8000000 ] && m=1
  sc=$(( left / m ))
  for j in $(seq 0 $((m-1))); do
    ss=$(( s + have + j*sc ))
    if [ "$j" = "$((m-1))" ]; then ee=$e; else ee=$(( s + have + (j+1)*sc - 1 )); fi
    q="$f.part$i.r$j"
    echo "part$i.r$j: $ss-$ee ($(( (ee-ss+1)/1000000 )) MB)  $(date +%H:%M:%S)"
    curl -sL -r "$ss-$ee" --retry 10 --retry-delay 4 --retry-all-errors \
         --connect-timeout 20 --speed-limit 2048 --speed-time 120 --max-time 7200 \
         -o "$q" "$BASE/$P" &
    pids+=($!)
    exp+=("$q $(( ee - ss + 1 ))"); order+=("$q")
  done
done

for p in "${pids[@]}"; do wait "$p"; done
echo "==== 分段下完 $(date +%H:%M:%S)"

ok=1
for line in "${exp[@]}"; do
  set -- $line
  n=$(stat -c %s "$1" 2>/dev/null || echo 0)
  [ "$n" != "$2" ] && { echo "缺 $1 ($n/$2)"; ok=0; }
done
if [ "$ok" = 1 ]; then
  cat "$f" "${order[@]}" > "$f.new"
  now=$(stat -c %s "$f.new")
  echo "拼装后 $now / $size"
  if [ "$now" = "$size" ]; then
    mv "$f.new" "$f"
    echo "OK 完整  sha256: $(sha256sum "$f" | cut -d' ' -f1)"
    rm -f "$f".part*
  else
    echo "大小不对, 保留 $f.new 与分段"
  fi
else
  echo "有分段没下全, 保留 .part* 可重跑本脚本(会跳过已完整的)"
fi
echo "==== 结束 $(date +%H:%M:%S)"
