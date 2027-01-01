#!/usr/bin/env bash
# p40 常驻服务启动脚本: HTTP 包装 p40_align.py
# 用法:
#   bash serve_p40.sh start [port]     # 后台启动, 默认 8000
#   bash serve_p40.sh stop
#   bash serve_p40.sh status
#   bash serve_p40.sh logs
set -uo pipefail

ROOT=/data/nfs/xiaoyu/audio_edit
PY=/home/xiaoyu/anaconda3/envs/diffpitcher/bin/python
PORT=${2:-8000}
PIDFILE=/tmp/p40_align_server.pid
LOGFILE=$ROOT/logs/server_$PORT.log

mkdir -p "$ROOT/logs" /tmp/p40_align_io

case "${1:-status}" in
  start)
    if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
      echo "已在运行 pid=$(cat "$PIDFILE")"; exit 0
    fi
    cd "$ROOT" || exit 1
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
    nohup "$PY" -u align_server.py --port "$PORT" --root "$ROOT" \
      > "$LOGFILE" 2>&1 &
    echo $! > "$PIDFILE"
    echo "启动中 pid=$! port=$PORT log=$LOGFILE"
    for i in $(seq 1 60); do
      sleep 2
      if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
        echo "就绪: $(curl -s http://127.0.0.1:$PORT/health)"; exit 0
      fi
    done
    echo "120s 未就绪, 查日志: $LOGFILE"; exit 1
    ;;
  stop)
    if [ -f "$PIDFILE" ]; then
      kill "$(cat "$PIDFILE")" 2>/dev/null && echo "已停"
      rm -f "$PIDFILE"
    else
      pkill -f "align_server.py --port $PORT" && echo "已停(无 pidfile)" || echo "未运行"
    fi
    ;;
  status)
    if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
      echo "运行中 pid=$(cat "$PIDFILE")"
      curl -s "http://127.0.0.1:$PORT/health" && echo
    else
      echo "未运行"
    fi
    ;;
  logs) tail -40 "$LOGFILE" ;;
  *) echo "用法: bash serve_p40.sh {start|stop|status|logs} [port]"; exit 2 ;;
esac
