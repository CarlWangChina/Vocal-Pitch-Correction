#!/usr/bin/env bash
# 把预处理甩到后台并立刻返回, 不受 ssh 断连影响。
#   bash start_bg.sh "<datasets>" "<gpu 列表>" "<额外参数>"
# 例: bash start_bg.sh "ori,outtune" "1,2,3,4,5,6,7"
set -u
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATASETS="${1:-ori,outtune}"
GPUS="${2:-1,2,3,4,5,6,7}"
EXTRA="${3:-}"

setsid nohup bash "$DIR/run_preprocess_align.sh" "$DATASETS" "$GPUS" "$EXTRA" \
    > /tmp/align_prep_launch.log 2>&1 < /dev/null &
disown
echo "已在后台启动: datasets=$DATASETS gpus=$GPUS extra=[$EXTRA]"
echo "启动日志 /tmp/align_prep_launch.log, 各 shard 日志 /tmp/align_prep_*_gpu*.log"
