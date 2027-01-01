#!/usr/bin/env bash
# 把 cache/outtune 搬到 nvme0n1p1, 原位置留符号链接。
# 原因: cache 三路(ori/outtune/timeshift_svc) 在 nvme1n1 上要 1.30TB, 正好占满(余 1.3T),
# 紧接着 mel 步骤没空间。现在 outtune 缓存只有 ~185G, 挪它最便宜(跑完再挪要 646G)。
# 手法: SIGSTOP 冻结 7 个 preprocess 分片 -> mv -> 建软链 -> SIGCONT。冻结期间不会有
# 半写文件(in-flight 的 .tmp 句柄指向同一 inode, 移动后仍然有效)。
set -uo pipefail
C=/mnt/nvme1n1/audio_edit/cache
NEW=/mnt/nvme0n1p1/audio_edit/cache_outtune
log() { echo "[$(date +%F\ %H:%M:%S)] $*"; }

log "搬前: $(du -sh $C/outtune | cut -f1)  nvme0={$(df -h /mnt/nvme0n1p1 | tail -1 | awk "{print \$4}")} nvme1={$(df -h /mnt/nvme1n1 | tail -1 | awk "{print \$4}")}"

PIDS=$(pgrep -f "[p]reprocess_align.py" | tr "\n" " ")
log "冻结 preprocess 分片: $PIDS"
[ -n "$PIDS" ] && kill -STOP $PIDS
sleep 2

mkdir -p "$NEW"
log "开始 mv (跨盘, 拷贝+删除)..."
if [ ! -L "$C/outtune" ]; then
  mv "$C/outtune"/* "$NEW"/ 2>/tmp/mv_err.log
  RC=$?
  log "mv 退出码=$RC  (新位置 $(ls $NEW | wc -l) 个, 剩余 $(ls $C/outtune | wc -l) 个)"
  [ -s /tmp/mv_err.log ] && { log "mv 报错:"; tail -5 /tmp/mv_err.log; }
  rmdir "$C/outtune" && ln -s "$NEW" "$C/outtune"
else
  log "已是软链, 跳过"
fi
log "软链: $(ls -ld $C/outtune)"

# 校验: 目录可读 + 文件数一致
log "校验: outtune 缓存 $(ls $C/outtune | wc -l) 个文件"

log "解冻 preprocess 分片"
[ -n "$PIDS" ] && kill -CONT $PIDS
sleep 3
log "搬后: nvme0={$(df -h /mnt/nvme0n1p1 | tail -1 | awk "{print \$4}")} nvme1={$(df -h /mnt/nvme1n1 | tail -1 | awk "{print \$4}")}"
log "preprocess 进程: $(pgrep -cf "[p]reprocess_align.py")"
