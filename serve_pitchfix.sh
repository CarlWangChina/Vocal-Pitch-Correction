#!/usr/bin/env bash
# pitchfix 修音服务启动脚本 (mei_p40_server 部署版)
# 部署目录: /data/code/PythonProjects/pitchfix
# 用法:
#   bash serve_pitchfix.sh start [port]    # 后台启动, 默认 18002
#   bash serve_pitchfix.sh stop
#   bash serve_pitchfix.sh status
#   bash serve_pitchfix.sh logs
set -uo pipefail

export PITCHFIX_ROOT=${PITCHFIX_ROOT:-/data/code/PythonProjects/pitchfix}
# onnx2torch / rotary_embedding_torch / torchvision 装在 NFS (根盘只剩 20G)
export PYTHONPATH=${PYTHONPATH:-/data/nfs/xiaoyu/pylibs}
export TMPDIR=${TMPDIR:-/data/nfs/xiaoyu/tmp}
mkdir -p "$TMPDIR"
ROOT=$PITCHFIX_ROOT
PY=/home/xiaoyu/anaconda3/envs/diffpitcher/bin/python
PORT=${2:-18002}
GPU=${GPU:-0}
PIDFILE=/tmp/pitchfix_service_p40.pid
LOGFILE=$ROOT/logs/server_$PORT.log

mkdir -p "$ROOT/logs" /tmp/pitchfix_svc_io

case "${1:-status}" in
  start)
    if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
      echo "已在运行 pid=$(cat "$PIDFILE")"; exit 0
    fi
    cd "$ROOT/pitchfix_service" || exit 1
    PITCHFIX_ROOT="$ROOT" CUDA_VISIBLE_DEVICES=$GPU \
      nohup "$PY" -u pitchfix_server.py --port "$PORT" --gpu 0 \
      > "$LOGFILE" 2>&1 &
    echo $! > "$PIDFILE"
    echo "启动中 pid=$! port=$PORT cuda=$GPU root=$ROOT log=$LOGFILE"
    for i in $(seq 1 30); do
      sleep 2
      if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
        echo "就绪: $(curl -s http://127.0.0.1:$PORT/health)"; exit 0
      fi
    done
    echo "60s 未就绪, 查日志: $LOGFILE"; tail -30 "$LOGFILE"; exit 1
    ;;
  stop)
    if [ -f "$PIDFILE" ]; then
      kill "$(cat "$PIDFILE")" 2>/dev/null && echo "已停"
      rm -f "$PIDFILE"
    else
      pkill -f "pitchfix_server.py --port $PORT" && echo "已停(无 pidfile)" || echo "未运行"
    fi
    pkill -f "run_pitchfix_job.py" 2>/dev/null
    ;;
  status)
    if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
      echo "运行中 pid=$(cat "$PIDFILE")"
      curl -s "http://127.0.0.1:$PORT/health" && echo
    else
      echo "未运行"
    fi
    ;;
  logs) tail -60 "$LOGFILE" ;;
  *) echo "用法: bash serve_pitchfix.sh {start|stop|status|logs} [port]"; exit 2 ;;
esac
