#!/bin/bash

# 用法: ./start_service.sh <进程数量n> <机器id>
# 示例: ./start_service.sh 4 6
# 无论脚本在哪里执行，都从 /home/pitchfix/release_build_out 启动服务

set -e

if [ "$#" -ne 2 ]; then
    echo "Usage: $0 <n_processes> <machine_id>"
    echo "Example: $0 4 6"
    exit 1
fi

N="$1"
MACHINE_ID="$2"

if ! [[ "$N" =~ ^[0-9]+$ ]] || [ "$N" -le 0 ]; then
    echo "Error: n_processes must be a positive integer"
    exit 1
fi

WORK_DIR="/home/pitchfix/release_build_out"
LOG_DIR="/data/code/PythonProjects/DiffPitcher/dynamic-pitchshift/log"

if [ ! -d "$WORK_DIR" ]; then
    echo "Error: work directory does not exist: $WORK_DIR"
    exit 1
fi

# 初始化 conda shell hook（兼容 ssh 非交互式执行）
# 优先使用当前可用的 conda 命令注册 shell 函数
if command -v conda &> /dev/null; then
    CONDA_BIN="$(command -v conda)"
    eval "$("$CONDA_BIN" shell.bash hook 2> /dev/null)" || true
fi

# 如果还没初始化，尝试常见安装路径的 conda.sh
if ! command -v conda &> /dev/null; then
    for init in \
        "$HOME/miniconda3/etc/profile.d/conda.sh" \
        "$HOME/anaconda3/etc/profile.d/conda.sh" \
        "/opt/miniconda3/etc/profile.d/conda.sh" \
        "/opt/anaconda3/etc/profile.d/conda.sh"
    do
        if [ -f "$init" ]; then
            source "$init"
            break
        fi
    done
fi

if ! command -v conda &> /dev/null; then
    echo "Error: conda not found. Please initialize conda first."
    exit 1
fi

# 切换到 pitchfix conda 环境
conda activate pitchfix

# 结束当前用户的所有 uvicorn 进程
echo "Stopping existing uvicorn processes for user $(whoami)..."
pkill -u "$(whoami)" -f "uvicorn" -9 || true

# 等待所有 uvicorn 进程真正结束（最多 30 秒）
max_wait=30
waited=0
while pgrep -u "$(whoami)" -f "uvicorn" > /dev/null && [ "$waited" -lt "$max_wait" ]; do
    sleep 1
    waited=$((waited + 1))
done

if pgrep -u "$(whoami)" -f "uvicorn" > /dev/null; then
    echo "Warning: some uvicorn processes did not exit within ${max_wait}s, continuing anyway"
else
    echo "All uvicorn processes exited."
fi

# 确保目录切换到发布包根目录
cd "$WORK_DIR"
mkdir -p "$LOG_DIR"

echo "Starting $N processes on machine $MACHINE_ID from $WORK_DIR..."

for ((i = 0; i < N; i++)); do
    PORT=$((8000 + i))
    LOG_FILE="$LOG_DIR/log-${MACHINE_ID}-${i}.log"

    echo "  GPU_IDS=$i, port=$PORT, log=$LOG_FILE"
    GPU_IDS="$i" nohup uvicorn pitchfix.f0_replace_server:app \
        --host 0.0.0.0 \
        --port "$PORT" \
        > "$LOG_FILE" 2>&1 &
done

echo "Done. Started $N background processes."
