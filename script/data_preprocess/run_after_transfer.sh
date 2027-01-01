#!/usr/bin/env bash
# 传输完成后执行: 删除同名旧 mp3 及下游产物 -> 重新生成 ids.txt。
# 由 /tmp/dup_ids.txt(713 个与新增 m4a 同名的旧 id)驱动。跑完这一步再跑 f0/outtune/timeshift/preprocess。
set -o pipefail
cd /home/w-4090/projects/audio_edit
source /home/w-4090/miniconda3/etc/profile.d/conda.sh
conda activate audio_edit

echo "=== 传输完成度 ==="
M4A=$(ls data/audio_ori/*.m4a 2>/dev/null | wc -l)
MP3=$(ls data/audio_ori/*.mp3 2>/dev/null | wc -l)
echo "m4a=$M4A (应 20000)  mp3=$MP3 (应 4588-713=3875)"

echo "=== 删除 $(wc -l < /tmp/dup_ids.txt) 个同名旧 id 的 mp3 + f0 + timeshift + outtune + cache ==="
DUP=0
while read -r id; do
  [ -z "$id" ] && continue
  rm -f "data/audio_ori/$id.mp3" \
        "data/audio_f0/$id.csv" \
        "data/audio_timeshift/$id.m4a" \
        "data/audio_outtune/$id.m4a" \
        "data/cache/ori/$id.npz" \
        "data/cache/outtune/$id.npz" \
        "data/cache/timeshift/$id.npz"
  DUP=$((DUP+1))
done < /tmp/dup_ids.txt
echo "已删除同名 id 数: $DUP"

echo "=== 重新生成 ids.txt(全部 ori stem, 应 23875) ==="
python script/data_preprocess/audio_align/preprocess_align.py --datasets ori --build-ids-only --rebuild-id-list
echo "ids.txt 行数: $(wc -l < data/cache/ids.txt)"
echo "PREP_DONE $(date +%H:%M:%S)"
