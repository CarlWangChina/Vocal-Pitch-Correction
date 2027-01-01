#!/bin/bash
# 按字节序拼装 noise/data_000036.parquet(链路偏移逐段核对过, 正好铺满 424963996),
# 再用 HF 的 LFS sha256 校验; 通过才替换原文件并清掉分段。
D=/home/w-4090/projects/audio_edit/data/DNS-Noise
f=$D/noise/data_000036.parquet
size=424963996
L="$f $f.part0 $f.part1 $f.part1.r0 $f.part1.r1 $f.part2 $f.part2.r0 $f.part2.r1 $f.part3 $f.part4 $f.part5 $f.part5.r0 $f.part5.r1"
tot=0
for q in $L; do
  n=$(stat -c %s "$q" 2>/dev/null || echo 0)
  printf '%12s  %s\n' "$n" "$q"
  [ "$n" = 0 ] && { echo "缺文件 $q"; exit 1; }
  tot=$(( tot + n ))
done
echo "合计 $tot / 目标 $size"
[ "$tot" != "$size" ] && { echo "字节总和不符, 不拼"; exit 1; }

cat $L > "$f.new"
n=$(stat -c %s "$f.new")
echo "拼装产出 $n"
[ "$n" != "$size" ] && { echo "大小不对, 保留 $f.new"; exit 1; }

got=$(sha256sum "$f.new" | cut -d' ' -f1)
want=$(awk '$1=="noise/data_000036.parquet"{print $2}' /tmp/dns_sha256.txt)
echo "sha256 实得 $got"
echo "sha256 应得 $want"
if [ "$got" = "$want" ]; then
  mv "$f.new" "$f"
  rm -f "$f".part*
  echo "OK 校验通过, 已替换为完整文件并清理分段"
else
  echo "sha256 不符! 保留 $f.new 与分段供排查"
  exit 1
fi
