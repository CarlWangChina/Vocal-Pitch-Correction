#!/usr/bin/env bash
# 自检入口（在 p40 上执行）。用法: bash scripts/run_selfcheck.sh <m4a或wav>
set -e
ENGINE="$(cd "$(dirname "$0")/.." && pwd)"
PY=/home/xiaoyu/anaconda3/envs/diffpitcher/bin/python
SRC="${1:-/data/nfs/xiaoyu/audio_edit/test_audio/197644.orig.m4a}"
TURBO_DIR="${TURBO_DIR:-$ENGINE/../models/turbo}"
VAE_DIR="${VAE_DIR:-/data/nfs/xiaoyu/audio_edit/models/ace-step/vae}"
WORK=/tmp/pitchdit_selfcheck
mkdir -p "$WORK"

# 归一 48k mono f32（m4a/wav 皆可; ffmpeg 用 pcm_f32le, 它没有 sample_fmt=f32 选项）
EXT="${SRC##*.}"
WAV="$WORK/input_48k.wav"
if [ "$EXT" = "wav" ]; then
  $PY - "$SRC" "$WAV" <<'PYEOF'
import sys, soundfile as sf
src, dst = sys.argv[1], sys.argv[2]
w, sr = sf.read(src, dtype="float32", always_2d=True)
if sr != 48000 or w.shape[1] != 1:
    import librosa
    w = librosa.resample(w.mean(axis=1), orig_sr=sr, target_sr=48000)
    sf.write(dst, w, 48000, subtype="FLOAT")
else:
    import shutil; shutil.copy(src, dst)
PYEOF
else
  ffmpeg -y -i "$SRC" -ac 1 -ar 48000 -c:a pcm_f32le "$WAV" 2>/dev/null
fi
echo "== selfcheck wav=$WAV"
CUDA_VISIBLE_DEVICES=${GPU:-0} $PY "$ENGINE/scripts/selfcheck.py" \
  --turbo-dir "$TURBO_DIR" --vae-dir "$VAE_DIR" --wav "$WAV" --seconds 10
