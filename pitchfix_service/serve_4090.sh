#!/usr/bin/env bash
# pitchfix 修音服务启动脚本(4090 机): 部署目录 /home/w-4090/projects/audio_edit/pitchfix_service
# 用法:
#   bash serve_4090.sh start [port]    # 后台启动, 默认 18002, 固定 2 号卡
#   bash serve_4090.sh stop
#   bash serve_4090.sh status
#   bash serve_4090.sh logs
set -uo pipefail

ROOT=/home/w-4090/projects/audio_edit/pitchfix_service
PY=/home/w-4090/miniconda3/envs/audio_edit/bin/python
PORT=${2:-18002}
GPU=${GPU:-2}
PIDFILE=/tmp/pitchfix_service_4090.pid
LOGFILE=$ROOT/logs/server_$PORT.log

mkdir -p "$ROOT/logs" /tmp/pitchfix_svc_io

case "${1:-status}" in
  start)
    if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
      echo "已在运行 pid=$(cat "$PIDFILE")"; exit 0
    fi
    cd "$ROOT" || exit 1
    nohup "$PY" -u pitchfix_server.py --port "$PORT" --gpu "$GPU" \
      > "$LOGFILE" 2>&1 &
    echo $! > "$PIDFILE"
    echo "启动中 pid=$! port=$PORT gpu=$GPU log=$LOGFILE"
    for i in $(seq 1 30); do
      sleep 2
      if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
        echo "就绪: $(curl -s http://127.0.0.1:$PORT/health)"; exit 0
      fi
    done
    echo "60s 未就绪, 查日志: $LOGFILE"; exit 1
    ;;
  stop)
    if [ -f "$PIDFILE" ]; then
      kill "$(cat "$PIDFILE")" 2>/dev/null && echo "已停"
      rm -f "$PIDFILE"
    else
      pkill -f "pitchfix_server.py --port $PORT" && echo "已停(无 pidfile)" || echo "未运行"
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
  *) echo "用法: bash serve_4090.sh {start|stop|status|logs} [port]"; exit 2 ;;
esac
