#!/bin/bash
# 并行版: 逐文件 curl 续传 humanify/DNS-Noise(服务器直连 HF 不通, 走 hf-mirror)。
# 单连接实测只有 14 KB/s(镜像限速), 并行 -P 6 抢带宽。断线靠 -C - 续, 幂等可重跑。
BASE=https://hf-mirror.com/datasets/humanify/DNS-Noise/resolve/main
D=/home/w-4090/projects/audio_edit/data/DNS-Noise
one() {
  path="$1"; size="$2"
  f="$D/$path"
  mkdir -p "$(dirname "$f")"
  cur=0; [ -f "$f" ] && cur=$(stat -c %s "$f")
  if [ "$cur" = "$size" ]; then echo "SKIP $path"; return 0; fi
  echo "=== $path ($cur/$size)  $(date +%H:%M:%S)"
  curl -sL -C - --retry 10 --retry-delay 4 --retry-all-errors \
       --connect-timeout 20 --max-time 7200 -o "$f" "$BASE/$path"
  n=$(stat -c %s "$f" 2>/dev/null || echo 0)
  if [ "$n" = "$size" ]; then echo "OK   $path  $(date +%H:%M:%S)"
  else echo "FAIL $path ($n/$size)"; return 1; fi
}
export -f one
export BASE D
grep -v '^#' /tmp/dns_files.txt | grep . | xargs -P 6 -n 2 bash -c 'one "$0" "$1"'
echo "==== 本轮结束 $(date +%H:%M:%S)"
