#!/usr/bin/env bash
# diffusion 原型一键流水线: 建 id 列表 -> 编码 outtune latent -> 生成 z_hat -> 训练 -> eval
set -o pipefail   # 不要用 set -u(conda.sh 引用未导出的 PS1)

source /home/w-4090/miniconda3/etc/profile.d/conda.sh
conda activate acestep
cd /home/w-4090/projects/audio_edit/audio_align_ace

ROOT=/home/w-4090/projects/audio_edit
N_TRAIN=100
IDLIST=$ROOT/data/cache/ids_diffusion_proto.txt

echo "==== 1) 建 id 列表 ($N_TRAIN 训练 + 8 测试) ===="
python - "$IDLIST" "$N_TRAIN" <<'EOF'
import sys
out, n = sys.argv[1], int(sys.argv[2])
TEST = ["181950","188067","197644","200070","201297","202501","203030","203150"]
ids = [ln.strip() for ln in open("/home/w-4090/projects/audio_edit/data/cache/ids_complete.txt") if ln.strip()]
train = [s for s in ids if s not in TEST][:n]
with open(out, "w") as f:
    for s in train + TEST:
        f.write(s + "\n")
print("wrote", len(train), "train +", len(TEST), "test ->", out)
EOF

echo "==== 2) 编码 outtune latent ===="
python encode_outtune_latent.py --gpu 0 --id-list "$IDLIST"

echo "==== 3) 生成 transformer z_hat ===="
python gen_transformer_zhat.py --gpu 0 --id-list "$IDLIST" \
  --ckpt "$ROOT/models/audio_align_ace_gan/ckpts/step2000.pt"

echo "==== 4) 训练 diffusion ===="
python train_diffusion.py --gpu 0 --id-list "$IDLIST" --limit "$N_TRAIN" \
  --epochs 100 --batch-size 8 --lr 1e-4 --window-len 750 \
  --out "$ROOT/test_output/diffusion"

echo "ALL DONE"
