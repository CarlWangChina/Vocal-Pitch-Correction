# audio_outtune_noise —— 跑调 + 随机噪声 数据集

**建立于 2026-09-29**。在 `audio_outtune`（跑调、节奏不变）的基础上随机叠加真实噪声，
作为对齐模型（第四代 `audio_align_ace_rvq`）的**抗噪/鲁棒性**训练数据。

## 位置

| 项 | 路径 |
|---|---|
| 输出目录 | `/home/w-4090/projects/audio_edit/data/audio_outtune_noise/{id}.m4a` |
| 物理路径 | `/mnt/nvme0n1p1/audio_edit/data/audio_outtune_noise/`（`data` 是软链） |
| 生成脚本 | `/home/w-4090/projects/audio_edit/script/data_preprocess/audio_make_outtune_noise.py` |
| 校验脚本 | `/home/w-4090/projects/audio_edit/script/data_preprocess/verify_outtune_noise_snr.py` |
| SNR 清单 | `<out-dir>/snr_manifest.csv`（逐文件 id / snr / 噪声来源 / gain / rms） |

## 参数（本次采用的设定）

| 项 | 取值 |
|---|---|
| 输入 | `data/audio_outtune/{id}.m4a`（23874 个，44.1 kHz 立体声 aac ~190 kbps） |
| 噪声源 | `data/DNS-Noise/noise/*.parquet`（48 文件 / 344 row group / **63810 条** 24 kHz 单声道 FLAC） |
| 抽样 | 按 row group 的行数做**按行均匀**随机抽，只读命中的那一个 row group（不读全表） |
| SNR | **均匀随机 5 ~ 25 dB**（按源音频 RMS 归一） |
| 立体声 | 左右声道用**同一条**噪声（环境噪声语义，通道间相关） |
| 输出 | `{id}.m4a`，aac 192k / **44.1 kHz 立体声**（与输入同规格） |
| 峰值 | 限幅保护的等比衰减阈值 0.999（等比衰减不改变 SNR），实测峰值全部 ≤ 0.95 |
| 随机种子 | `--seed 0` + 文件序号；逐文件可复现（清单里记了噪声 parquet/row group/row，可精确回溯） |

**24 kHz → 44.1 kHz 的重采样交给 ffmpeg**（`-ar 44100`），噪声带限 12 kHz，
所以 12 kHz 以上只有 AAC 编码噪声，没有真实高频噪声。要更高频的噪声得另补宽带源。

## 常用命令

```bash
cd /home/w-4090/projects/audio_edit/script/data_preprocess
P=/home/w-4090/miniconda3/envs/acestep/bin/python      # 该 env 有 pyarrow

# 冒烟 / 小批
$P audio_make_outtune_noise.py --sample 20 --seed 0 --workers 8 \
   --out-dir /tmp/outtune_noise_pilot

# 全量（23874 个，约 123 G，输出到 nvme0n1p1）
$P audio_make_outtune_noise.py --workers 16 \
   --out-dir /home/w-4090/projects/audio_edit/data/audio_outtune_noise

# 断点续跑（默认 --skip-existing，已存在的输出自动跳过）
# 分片跑（多进程/多机）
$P audio_make_outtune_noise.py --workers 16 --shard 0 --num-shards 4

# 独立复算 SNR（与源音频相减求残差）
$P verify_outtune_noise_snr.py /home/w-4090/projects/audio_edit/data/audio_outtune_noise 200
```

## 已验证（2026-09-29 试跑 20 首）

- 20/20 生成成功，用时 53 s（8 worker）→ 单首约 2.7 s；全量约 **18~20 小时**（按 16 worker 估）
- 输出规格核对：`codec=aac sample_rate=44100 channels=2`，与输入一致
- **独立复算 SNR**：目标 vs 实测偏差中位 **-0.23 dB**，范围 [-2.47, +0.30]
  偏差来自 AAC 二次编码噪声（输入要先解码），SNR 越高偏差越大（24 dB 样本 -2.47 dB），
  低 SNR 样本几乎无偏差 —— 说明混音增益计算正确，不是配方错误。
- 实测峰值全部 ≤ 0.95，无削顶。

## 注意

1. **必须用有 pyarrow 的 env**（`acestep`）；`audio_edit` env 没有 pyarrow。
2. 输出落在 `nvme0n1p1`（余 827 G），**不要写到 `nvme1n1`**（cache 盘 100% 满）。
3. 训练侧要用这个数据集，需要改 `dataset.py` 的三元组读取（目前只有 ori/timeshift/outtune 三路）；
   本数据集是**旁路新增**，不影响现有训练的数据组织，接入方式待定。
4. 噪声是 24 kHz 带限 12 kHz，而本工程 VAE 是 48 kHz —— 高频差异请留意。

## 试听样本

本地（Hermes 容器侧）：`/workspace/audio_edit/pilot_outtune_noise/`
├── `noisy/` 20 个加噪产物
├── `orig/`  对应的 20 个原始 outtune（对照听）
└── `snr_manifest.csv`
