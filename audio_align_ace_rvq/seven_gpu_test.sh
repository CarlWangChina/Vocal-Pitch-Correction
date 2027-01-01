#!/bin/bash
# 7 卡 DDP 训练测试 —— 目的: 验证 --nproc_per_node=7 时 7 个 rank 是否真的都起得来、
# 是否 7 张卡都真的在算、以及单步耗时相比单卡的加速比。
#
# 安全性:
#   - 不写任何真实 ckpt(--ckpt-dir 指到 /tmp/sevengpu/ckpt)
#   - 20 步跑完就退(--max-steps 20)
#   - 物理卡 1 留给正在跑的 phase 2, 测试用 0,2,3,4,5,6,7 这 7 张
#   - cache 只读
set -uo pipefail

R=/home/w-4090/projects/audio_edit
PY=/home/w-4090/miniconda3/envs/acestep/bin
T=/tmp/sevengpu

rm -rf "$T"; mkdir -p "$T/ckpt"

# 配置: 以线上 config.yaml 为底, 只改 cache_dir 指向真实 cache(本来就是),
# 并把 num_workers 降到 2 —— 7 rank x 8 worker = 56 个 worker 会跟 phase 2 抢
# CPU/RAM(每 worker 一个 batch 约 470MB), 测试不需要那么大的加载并行度。
sed -e "s#^  num_workers:.*#  num_workers: 2#" \
    "$R/audio_align_ace_rvq/config.yaml" > "$T/config_7gpu.yaml"

echo "=== 测试配置关键项 ==="
grep -nE "^cache_dir|^id_list|^  num_workers|^  ot_route|^  batch_size|^  epochs|^  lr:" "$T/config_7gpu.yaml"

cd "$R/audio_align_ace_rvq" || exit 1

# 先记录基线: 现在哪些卡在算
echo
echo "=== 启动前 GPU 状态 ==="
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
echo "启动前 GPU 上的计算进程数: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c . )"

echo
echo "=== 启动 7 rank (物理卡 0,2,3,4,5,6,7) ==="
CUDA_VISIBLE_DEVICES=0,2,3,4,5,6,7 \
PYTORCH_ALLOC_CONF=expandable_segments:True \
OMP_NUM_THREADS=1 \
nohup "$PY/torchrun" --nproc_per_node=7 --master_port=29680 train.py \
  --config "$T/config_7gpu.yaml" --max-steps 20 --ckpt-dir "$T/ckpt" \
  > "$T/run.log" 2>&1 &
TP=$!
echo "$TP" > "$T/torchrun.pid"
echo "torchrun pid = $TP"

# 观察 4 个时间点: agent 进程数 / 有 CUDA context 的卡数 / 各卡利用率
for i in 1 2 3 4 5 6; do
  sleep 40
  NA=$(pgrep -P "$TP" -c 2>/dev/null || echo 0)
  NW=$(pgrep -f "[t]rain\.py" -c 2>/dev/null || echo 0)
  NC=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | sort -u | grep -c . )
  echo "--- T+$((i*40))s : torchrun 的子进程(应为 7) = $NA ; train.py 进程总数 = $NW ; 有 CUDA context 的卡数 = $NC"
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | tr '\n' ' '; echo
  if ! kill -0 "$TP" 2>/dev/null; then echo "(torchrun 已退出, 停止观察)"; break; fi
done

echo
echo "=== 每个 agent 的 RANK/LOCAL_RANK/GPU ==="
for p in $(pgrep -P "$TP" 2>/dev/null); do
  printf "pid=%s " "$p"
  tr '\0' '\n' < "/proc/$p/environ" 2>/dev/null | grep -E "^(RANK|LOCAL_RANK)=" | tr '\n' ' '
  echo
done

echo
echo "=== 运行日志(全部) ==="
grep -vE "FutureWarning|WeightNorm|warnings.warn|^\s*$" "$T/run.log" | tail -60

echo
echo "=== 最终 GPU 状态 ==="
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
echo "=== 测试 ckpt 产物 ==="
ls -la "$T/ckpt/"
