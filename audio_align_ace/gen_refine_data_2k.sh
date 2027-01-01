#!/usr/bin/env bash
# 扩数据: 给 2000 首训练曲生成 z_hat + outtune_lat, 分 8 卡并行, 断点续跑(已存在跳过)
set -o pipefail

source /home/w-4090/miniconda3/etc/profile.d/conda.sh
conda activate acestep
cd /home/w-4090/projects/audio_edit/audio_align_ace

ROOT=/home/w-4090/projects/audio_edit
CACHE=$ROOT/data/cache
IDLIST=$CACHE/ids_refine_2k.txt
NTRAIN=2000

echo "==== 1) 建训练 id 列表 ($NTRAIN 首, 排除 8 首测试) ===="
python - "$IDLIST" "$NTRAIN" <<'EOF'
import sys
out, n = sys.argv[1], int(sys.argv[2])
TEST = ["181950","188067","197644","200070","201297","202501","203030","203150"]
ids = [ln.strip() for ln in open("/home/w-4090/projects/audio_edit/data/cache/ids_complete.txt") if ln.strip()]
train = [s for s in ids if s not in TEST][:n]
with open(out, "w") as f:
    f.write("\n".join(train) + "\n")
print("wrote", len(train), "train ids ->", out)
EOF

echo "==== 2) 切成 4 份子列表 (每卡一份) ===="
awk 'NR%4==1' "$IDLIST" > /tmp/ids_s0.txt
awk 'NR%4==2' "$IDLIST" > /tmp/ids_s1.txt
awk 'NR%4==3' "$IDLIST" > /tmp/ids_s2.txt
awk 'NR%4==0' "$IDLIST" > /tmp/ids_s3.txt
wc -l /tmp/ids_s*.txt

echo "==== 3) 生成 z_hat (GPU 0-3, transformer) ===="
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i nohup python gen_transformer_zhat.py --gpu 0 \
    --id-list /tmp/ids_s$i.txt --max-frames 750 \
    --ckpt "$ROOT/models/audio_align_ace_gan/ckpts/step2000.pt" \
    > /tmp/gen_zhat_$i.log 2>&1 &
done

echo "==== 4) 生成 outtune_lat (GPU 4-7, VAE) ===="
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$((i+4)) nohup python encode_outtune_latent.py --gpu 0 \
    --id-list /tmp/ids_s$i.txt \
    > /tmp/gen_ot_$i.log 2>&1 &
done

echo "launched 4 zhat + 4 outtune_lat jobs. 等待完成..."
wait

echo "==== 5) 核对生成数量 ===="
Z=$(ls "$CACHE"/zhat/*.npy 2>/dev/null | wc -l)
O=$(ls "$CACHE"/outtune_lat/*.npy 2>/dev/null | wc -l)
echo "zhat=$Z outtune_lat=$O (目标 >= $NTRAIN + 8 测试)"

echo "ALL DATA DONE"
