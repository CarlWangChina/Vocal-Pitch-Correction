#!/usr/bin/env bash
# 重跑 timeshift_svc 里因 OOM 失败的超长曲。
# 背景: 14 分片 = 每卡 2 进程, 每进程 ~12GB; 4000s+ 的超长曲张量随长度线性涨 -> OOM。
# 这里改用单进程独占 GPU 0(24GB 空闲), 并开 expandable_segments 减少碎片。
# 仍失败的就是 24GB 单卡真放不下的(预计 4000s+ 那几首), 下游会跳过(24/17000 = 0.14%)。
set -uo pipefail
cd /home/w-4090/projects/audio_edit
source /home/w-4090/miniconda3/etc/profile.d/conda.sh
conda activate audio_edit
D=/mnt/nvme0n1p1/audio_edit/data
log() { echo "[$(date +%F\ %H:%M:%S)] $*"; }

# 656851 源文件不存在(timeshift 就没有), 不重试
grep -v '^656851$' /tmp/ts_svc.missing > /tmp/ts_svc.retry
log "重试 $(wc -l < /tmp/ts_svc.retry) 个 (排除 656851)"

CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python -u script/data_preprocess/audio_make_timeshift_svc.py \
  --src-dir "$D/audio_timeshift" --spk-dir "$D/spk16k" \
  --spk-map "$D/timeshift_svc_spk_map.tsv" --out-dir "$D/audio_timeshift_svc" \
  --id-list /tmp/ts_svc.retry --gpu 0 --shard 0 --num-shards 1 \
  > /tmp/tssvc_retry.log 2>&1
log "重试结束: $(tail -1 /tmp/tssvc_retry.log)"
log "现在产出: $(ls $D/audio_timeshift_svc | wc -l)"
log "仍缺: $(comm -23 /tmp/ids.want <(ls $D/audio_timeshift_svc | sed 's/\..*//' | sort) | tr '\n' ' ')"
