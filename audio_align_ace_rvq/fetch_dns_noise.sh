#!/bin/bash
# 逐文件 curl 续传 humanify/DNS-Noise(服务器直连 HF 不通, 走 hf-mirror)。
# 对照 /tmp/dns_files.txt 里的 (路径, 字节数) 清单, 只补缺的; 断线靠 -C - 续。
BASE=https://hf-mirror.com/datasets/humanify/DNS-Noise/resolve/main
D=/home/w-4090/projects/audio_edit/data/DNS-Noise
miss=0; ok=0; fail=0
while read -r path size; do
  case "$path" in \#*|"") continue;; esac
  f="$D/$path"
  mkdir -p "$(dirname "$f")"
  cur=0
  [ -f "$f" ] && cur=$(stat -c %s "$f")
  if [ "$cur" = "$size" ]; then ok=$((ok+1)); continue; fi
  miss=$((miss+1))
  echo "=== $path  ($cur/$size)"
  curl -sL -C - --retry 8 --retry-delay 4 --retry-all-errors \
       --connect-timeout 20 --max-time 3600 -o "$f" "$BASE/$path"
  n=$(stat -c %s "$f" 2>/dev/null || echo 0)
  if [ "$n" = "$size" ]; then echo "OK   $path"; else echo "FAIL $path ($n/$size)"; fail=$((fail+1)); fi
done < /tmp/dns_files.txt
echo "==== 已完整 $ok / 待下 $miss / 失败 $fail"
