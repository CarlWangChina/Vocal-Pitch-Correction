#!/usr/bin/env bash
set -euo pipefail
W=/home/w-4090/projects/audio_edit/weight_init
D=$W/pitchfix_data
C=$D/cache
AE=/home/w-4090/miniconda3/envs/audio_edit/bin/python
AC=/home/w-4090/miniconda3/envs/acestep/bin/python
GPUS=(2 3 4 5 6 7)
mkdir -p "$D/logs" "$C/timeshift"

echo "[$(date '+%F %T')] features: 4096 ids on GPU 2-7"
pids=()
for i in 0 1 2 3 4 5; do
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} ALIGN_NUM_THREADS=4 \
    "$AE" -u "$W/preprocess_timeshift_ext.py" \
    --datasets timeshift --id-list "$D/ids.txt" --cache-dir "$C" \
    --grid model25 --gpu 0 --shard "$i" --num-shards 6 \
    > "$D/logs/features_$i.log" 2>&1 &
  pids+=("$!")
done
for p in "${pids[@]}"; do wait "$p"; done

echo "[$(date '+%F %T')] mel: 12 CPU shards"
pids=()
for i in $(seq 0 11); do
  ALIGN_NUM_THREADS=3 "$AE" -u \
    /home/w-4090/projects/audio_edit/script/data_preprocess/audio_align/add_align_mel.py \
    --datasets timeshift --id-list "$D/ids.txt" --cache-dir "$C" \
    --mel-dtype float16 --grid model25 --shard "$i" --num-shards 12 \
    > "$D/logs/mel_$i.log" 2>&1 &
  pids+=("$!")
done
for p in "${pids[@]}"; do wait "$p"; done

echo "[$(date '+%F %T')] RVQ: GPU 2-7"
pids=()
for i in 0 1 2 3 4 5; do
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} ALIGN_NUM_THREADS=4 \
    "$AC" -u /home/w-4090/projects/audio_edit/audio_align_ace_rvq/encode_rvq_codes.py \
    --datasets timeshift --id-list "$D/ids.txt" --cache-dir "$C" \
    --gpu 0 --codebook-path /home/w-4090/projects/audio_edit/audio_align_ace_rvq/rvq_codebook.npy \
    --shard "$i" --num-shards 6 > "$D/logs/rvq_$i.log" 2>&1 &
  pids+=("$!")
done
for p in "${pids[@]}"; do wait "$p"; done

"$AE" - <<'PY'
from pathlib import Path
import numpy as np
w = Path('/home/w-4090/projects/audio_edit/weight_init/pitchfix_data')
ids = [x.strip() for x in open(w/'ids.txt') if x.strip()]
required = {'ppg', 'vec', 'f0', 'pd', 'mel', 'rvq_codes'}
bad = []
for sid in ids:
    p = w/'cache/timeshift'/f'{sid}.npz'
    try:
        with np.load(p, allow_pickle=False) as z:
            if not required.issubset(z.files):
                bad.append(sid)
    except Exception:
        bad.append(sid)
(w/'cache_bad_ids.txt').write_text('\n'.join(bad)+'\n')
print(f'CACHE_CHECK total={len(ids)} bad={len(bad)}')
if bad:
    raise SystemExit(1)
PY
echo "[$(date '+%F %T')] cache complete"
