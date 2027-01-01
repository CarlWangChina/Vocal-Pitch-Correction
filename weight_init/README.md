# 音频对齐模型等价初始化实验

## 1. 目标

将原 `f0_replace_pipeline.py` 中的两级对齐逻辑封装为带初始权重的 PyTorch 模型：

1. **关键点预对齐**：F0 峰值检测、整体平移、按响度分句的最大内点补偿、波形平移与片段复制。
2. **DTW 精细对齐**：Whisper／HuBERT 特征余弦距离、带状 Hard-DTW、20 ms→10 ms 映射及 F0 写回。

设计目标不是用普通神经网络近似所有算法，而是：

- 初始化时与原逻辑等价；
- 保留确定性动态规划和离散波形操作；
- 在模型中加入可训练的关键点残差头和 DTW 特征投影；
- 为后续 Soft-DTW 或下游损失训练提供入口。

## 2. 模型结构

```text
原始 ori／ref 音频和 F0
        │
        ▼
NeuralKeypointAligner
  ├─ 原 find_peaks 关键点检测
  ├─ 原整体最近邻 L1 平移求解
  ├─ 原分句最大内点扫描线求解
  ├─ Temporal CNN
  └─ 零初始化整体／分句残差头
        │
        ▼
平移后的 ori 波形
        │
        ├─ 重新提取 ori Whisper／HuBERT 和 F0
        └─ 提取 ref Whisper／HuBERT 和 F0
        │
        ▼
NeuralDTWAligner
  ├─ 恒等初始化特征投影 W=I、b=0
  ├─ L2 归一化与余弦代价矩阵
  ├─ 原 Librosa Hard-DTW 推理
  └─ 可选 Soft-DTW 训练损失
        │
        ▼
f0_map → 20 ms→10 ms 上采样 → ref F0 写回
```

组合模型为 `NeuralAlignmentPipeline`，其 checkpoint 同时包含：

- `keypoint.*`：Temporal CNN、整体残差头、分句残差头及固定配置 buffer；
- `dtw.*`：特征投影权重、偏置及 DTW 配置 buffer。

### 等价初始化

- 关键点整体和分句残差头的权重、偏置均为 0，因此初始 `Δk=0`。
- DTW 投影使用单位矩阵和零偏置，因此初始投影前后的特征相同。
- Hard-DTW 继续调用原 Librosa 求解器，保留窗口、边界和回溯行为。
- 模型会在关键点平移后重新提取 ori 特征，不复用平移前的缓存。

## 3. 文件说明

| 文件 | 用途 |
|---|---|
| `neural_dtw.py` | DTW 模型、恒等投影、Hard-DTW 和 Soft-DTW |
| `neural_keypoint.py` | 关键点模型、经典平移求解和零初始化残差头 |
| `neural_pipeline.py` | 关键点＋DTW 两级组合模型 |
| `reference_dtw.py` | 原 DTW 实现的对照副本 |
| `reference_keypoint.py` | 独立转写的原 `time_shift` 对照实现 |
| `reference_pipeline.py` | 原逻辑两级串联对照 |
| `time_shift.py` | 原整体关键点平移求解器 |
| `time_shift_inliers.py` | 原分句最大内点求解器 |
| `test_neural_dtw.py` | DTW 等价性及梯度测试 |
| `test_neural_keypoint.py` | 关键点、波形及残差权重测试 |
| `test_neural_pipeline.py` | 两级串联合成数据回归测试 |
| `run_experiment.py` | 合成特征 DTW 实验和初始化权重生成 |
| `run_real_audio_experiment.py` | 真实音频 DTW 对比实验 |
| `run_real_keypoint_experiment.py` | 真实音频关键点和平移波形实验 |
| `run_real_pipeline_experiment.py` | 真实音频完整两级串联实验 |
| `experiment_results.json` | 合成 DTW 实验结果 |
| `real_audio_results.json` | 真实音频 DTW 实验结果 |
| `real_keypoint_results.json` | 首批 3 组关键点实验结果 |
| `real_keypoint_sweep_results.json` | 后续 27 组关键点扩展实验结果 |
| `real_pipeline_results.json` | 完整串联实验结果 |

## 4. 初始化权重

| 权重文件 | 内容 |
|---|---|
| `initial_dtw_aligner.pt` | 32 维合成实验 DTW 投影 |
| `initial_whisper_dtw_aligner.pt` | Whisper 1280×1280 恒等投影 |
| `initial_hubert_dtw_aligner.pt` | HuBERT 256×256 恒等投影 |
| `initial_keypoint_aligner.pt` | 48 kHz、8 隐通道关键点模型；残差头全零 |
| `initial_alignment_pipeline_whisper.pt` | 关键点＋Whisper DTW 完整组合权重 |
| `initial_alignment_pipeline_hubert.pt` | 关键点＋HuBERT DTW 完整组合权重 |

加载组合权重示例：

```python
import torch
from neural_pipeline import NeuralAlignmentPipeline

payload = torch.load(
    "initial_alignment_pipeline_whisper.pt",
    map_location="cpu",
    weights_only=True,
)
model = NeuralAlignmentPipeline(**payload["config"])
model.load_state_dict(payload["model_state_dict"])
model.eval()
```

## 5. 运行环境与复现

远端目录：

```text
mei_4090_server_112:/home/w-4090/projects/audio_edit/weight_init
```

Python 环境：

```text
/home/w-4090/miniconda3/envs/audio_edit/bin/python
```

已验证环境包括 PyTorch 2.5.1+cu124、NumPy 2.2.6、Librosa 0.11.0，CUDA 可用。真实音频实验使用 GPU 2。

### 全部单元测试

```bash
cd /home/w-4090/projects/audio_edit/weight_init

/home/w-4090/miniconda3/envs/audio_edit/bin/python -m unittest -v \
  test_neural_dtw.py \
  test_neural_keypoint.py \
  test_neural_pipeline.py
```

当前结果：**9 项测试全部通过**。

### 合成 DTW 实验

```bash
/home/w-4090/miniconda3/envs/audio_edit/bin/python run_experiment.py
```

验证恒等投影、代价矩阵、Hard-DTW 映射、分句代价、上采样和 Soft-DTW 梯度。实验中 Soft-DTW 损失为 `9.793642`，投影层梯度范数为 `3.069204`，梯度有限且非零。

### 真实音频 DTW 实验

```bash
/home/w-4090/miniconda3/envs/audio_edit/bin/python \
  run_real_audio_experiment.py --device cuda:2
```

### 真实音频关键点实验

首批 3 组：

```bash
/home/w-4090/miniconda3/envs/audio_edit/bin/python \
  run_real_keypoint_experiment.py --device cuda:2 --sample-rate 48000
```

扩展到 `0003.wav`～`0029.wav`：

```bash
/home/w-4090/miniconda3/envs/audio_edit/bin/python \
  run_real_keypoint_experiment.py \
  --device cuda:2 \
  --sample-rate 48000 \
  --output real_keypoint_sweep_results.json \
  --clips $(seq -f "%04g.wav" 3 29)
```

### 真实音频完整串联实验

```bash
/home/w-4090/miniconda3/envs/audio_edit/bin/python \
  run_real_pipeline_experiment.py --device cuda:2 --sample-rate 48000
```

## 6. 真实音频数据

测试使用 M4Singer 中《有一种悲伤》的两个演唱版本：

```text
ori: /home/w-4090/projects/audio_edit/data/audio_ori_ext/m4singer/Alto-5#有一种悲伤
ref: /home/w-4090/projects/audio_edit/data/audio_ori_ext/m4singer/Alto-3#有一种悲伤
```

这些是同一歌曲、不同歌手的分句干声。实验不会修改原始音频。

## 7. 实验结果

### 7.1 DTW 单独验证

对 `0000.wav`、`0001.wav`、`0002.wav` 分别测试 Whisper 和 HuBERT，共 6 次对比：

- DTW `f0_map` 完全一致；
- 20 ms→10 ms 上采样映射完全一致；
- 整体和分句代价一致；
- 最终 F0 写回数组完全一致；
- 代价矩阵最大误差不超过 `5.96e-7`。

### 7.2 关键点单独验证

共验证 `0000.wav`～`0029.wav` 的 30 组真实音频：

- 30 组全部通过；
- 11 组触发非零整体平移，覆盖正向和负向平移；
- 覆盖多峰值、单峰值、无峰值及空关键点回退；
- 峰值位置、响度区间、整体平移、分句平移和 `seg_shifts` 一致；
- 输出波形逐采样点误差均为 0。

这批真实分句的分句补偿均为 0，因此另以确定性合成测试覆盖非零分句平移：原始 5 采样点平移和残差修正后的 6 采样点平移均通过，重叠片段复制结果正确。

### 7.3 完整串联验证

对 3 组真实音频和两种特征完成 6 次完整对比，每次包含 13 项检查，全部通过：

- 关键点输出波形一致；
- 平移后重新提取的特征逐元素一致，最大误差为 0；
- DTW 映射和上采样映射一致；
- 整体及分句代价一致；
- 最终 F0 写回完全一致；
- 代价矩阵最大误差为 `5.36e-7`。

| 分句 | 整体平移 | Whisper 平均代价 | HuBERT 平均代价 |
|---|---:|---:|---:|
| `0000.wav` | 0.00 秒 | 0.306290 | 0.270431 |
| `0001.wav` | -0.26 秒 | 0.355348 | 0.351278 |
| `0002.wav` | 0.00 秒 | 0.635934 | 0.527941 |

## 8. 数值与测试适配说明

1. **float32 转换**：原波形补零使用 `np.zeros`，可能将结果提升为 float64。实验在重新提取 Whisper／HuBERT 前统一转换为 float32，避免 mel 滤波器和音频矩阵类型不一致。
2. **CREPE 重复调用**：同一波形重复运行 CREPE 可能出现微小数值差异。完整串联对照中，两侧复用同一波形对应的 F0，以隔离被测对齐逻辑；Whisper／HuBERT 特征仍分别重新提取并严格比较。
3. **Whisper 噪声**：项目特征提取器保留 mel 噪声。参考侧与模型侧使用相同随机种子，确保对照特征一致。
4. **DTW 近似等代价路径**：高度周期化的合成特征可能存在多个近似最优路径，微小浮点误差即可改变回溯结果。因此串联单元测试使用非退化特征，真实音频仍保留逐帧映射严格断言。

## 9. 当前验证边界

- 已证明初始化功能等价、模型权重可控，并完成真实音频训练冒烟测试；尚未进行多轮正式训练或证明训练后优于原算法。
- Soft-DTW 已通过合成梯度测试，并在一轮真实音频冒烟训练中用于更新 DTW 投影。
- 真实音频分句补偿均为 0；非零分句补偿目前由确定性合成测试覆盖。
- 尚未执行最终 Samoye 音频渲染、主观听感评价或对齐质量优于原算法的证明。
- 高度退化输入可能出现不同但代价近似相同的 DTW 路径；需要严格一致时应直接复用原求解器和相同代价矩阵。

## 10. 训练入口

训练脚本为 `train_alignment.py`，测试为 `test_training.py`。默认加载对应特征的 `initial_alignment_pipeline_*.pt`，冻结外部 Whisper／HuBERT／CREPE 特征提取器。

支持三种模式：

- `--stage dtw`：只训练 DTW 投影层，损失为按帧归一化的 Soft-DTW 加恒等投影正则。
- `--stage keypoint`：只训练关键点 Temporal CNN 和残差头，使用软最近邻 L1、软内点、残差正则及搜索边界惩罚。
- `--stage alternating`：每个样本依次执行 DTW 和关键点更新，保存到同一个组合 checkpoint。

**交替模式不是穿过离散波形操作的全端到端反向传播**：DTW 使用经典关键点解对应的固定基线特征；关键点使用经典峰值附近的可微替代损失。Hard-DTW、波形重采样和整数采样点复制仍保留为推理操作。

### DTW 单独训练

```bash
/home/w-4090/miniconda3/envs/audio_edit/bin/python train_alignment.py \
  --stage dtw \
  --feature whisper \
  --device cuda:2 \
  --clips 0000.wav 0001.wav 0002.wav \
  --epochs 5 \
  --max-frames 64 \
  --output trained_alignment_dtw_whisper.pt
```

### 关键点单独训练

```bash
/home/w-4090/miniconda3/envs/audio_edit/bin/python train_alignment.py \
  --stage keypoint \
  --feature whisper \
  --device cuda:2 \
  --clips 0013.wav \
  --epochs 5 \
  --global-distance-temp 0.1 \
  --segment-distance-temp-samples 4800 \
  --segment-inlier-temp-samples 4800 \
  --output trained_alignment_keypoint_whisper.pt
```

### 两级交替训练

```bash
/home/w-4090/miniconda3/envs/audio_edit/bin/python train_alignment.py \
  --stage alternating \
  --feature whisper \
  --device cuda:2 \
  --clips 0001.wav \
  --epochs 1 \
  --max-frames 64 \
  --output trained_alignment_alternating_whisper.pt
```

可通过 `--checkpoint` 指定继续训练的初始 checkpoint。训练结束后生成：

- 指定的 `.pt`：组合模型权重、配置、训练参数和每个可训练参数的 L2 变化量；
- `*_history.json`：逐样本损失、Soft-DTW 数值和关键点残差指标。

## 11. 真实音频训练冒烟结果

### 交替模式

使用 `0001.wav` 进行一轮交替更新：

- DTW／Soft-DTW 损失：`0.553984`；
- `dtw.proj.weight` 更新量 L2：`1.278872`；
- `dtw.proj.bias` 更新量 L2：`0.035774`；
- 关键点残差保持 0，因为该样本的经典解已位于当前软替代损失的最优点，梯度为零。

产物：`smoke_trained_alignment_alternating_whisper.pt` 及对应 history JSON。

### 关键点模式

使用多峰值样本 `0013.wav` 和较低饱和度的软损失参数进行一轮更新：

- 关键点损失：`-0.077612`；
- 整体残差头权重更新量 L2：`0.002646`，偏置更新量约 `0.001`；
- 分句残差头权重更新量 L2：`0.002236`，偏置更新量约 `0.001`；
- 首步 Temporal CNN 不更新是零初始化输出头的正常现象；输出头变为非零后，后续步骤才会向编码器传播有效梯度。

产物：`smoke_trained_alignment_keypoint_whisper.pt` 及对应 history JSON。

加入训练损失测试后，当前共 **11 项单元测试全部通过**。

## 12. 正式训练建议

1. 先多轮训练 DTW 投影，并监控恒等投影偏移和 Hard-DTW 指标，防止破坏初始对齐能力。
2. 关键点经典解通常已接近原目标最优；若希望学到非零修正，应加入真实时间映射标签或下游对齐损失，而不只优化原目标的软近似。
3. 使用多峰值和非零残差样例检查梯度；不要仅凭损失非零判断参数一定更新。
4. 保留 Hard-DTW 和整数采样点操作作为推理路径。
5. 每次训练前后固定比较峰值、平移量、DTW 映射、分句代价及最终 F0，并补充完整渲染与听感评估。

## 13. 三元组修音训练（2026-11-05）

### 13.1 任务与数据组合

本轮把前面的关键点＋DTW 组合用于实际修音训练：

```text
audio_outtune_ext  （跑调、保留节奏）       -> 待修正输入 / ot 槽
audio_timeshift_ext（时间偏移、提供旋律）   -> 关键点＋DTW 对齐后进入 ts 槽
audio_ori          （原音频）               -> RVQ 码与 F0 的训练目标
```

数据文档为 `/home/w-4090/projects/audio_edit/data/README.md`。原生产 `cache/timeshift` 当前为空，而 `timeshift_svc` 是额外换音色的路线。本轮没有把它冒充为原始时间偏移数据，而是从 `audio_timeshift_ext` 重新生成独立缓存。

独立数据目录：

```text
/home/w-4090/projects/audio_edit/weight_init/pitchfix_data
```

本次确定性抽取 4096 条不超过 12 秒的短音频，随机种子 `20261105`：

- 时长最小／中位／最大：`1.088 / 5.248 / 12.0` 秒；
- 训练 4015 条，验证 81 条；
- `cache/ori` 和 `cache/outtune` 链接到已有生产缓存，只读复用；
- `cache/timeshift` 为本实验新生成，包含 `ppg/vec/f0/pd/mel/rvq_codes`；
- 4096 条缓存完整性检查：`bad=0`。

### 13.2 组合模型如何进入修音训练

`alignment_prior.py` 加载 `initial_alignment_pipeline_whisper.pt`，对每个三元组执行：

1. 用原 `NeuralKeypointAligner` 在原始波形和 100 Hz F0 上计算整体平移，包含零初始化残差头；
2. 用组合模型中的 Whisper DTW 恒等投影计算 25 Hz 缓存特征余弦代价；
3. 用原 Librosa Hard-DTW 求 `outtune/ori` 帧到原始 `timeshift` 帧的映射；
4. `PitchFixDataset` 用同一个 `ts_map` 同时重排 timeshift 的连续特征和 RVQ 码；
5. RVQ 修音模型学习原音频的 16 层 RVQ 码和 F0，推理由 ACE-Step VAE 解码为 WAV。

这里保留的是**离散关键点＋DTW 预处理先验＋可训练修音模型**，不是穿过 Librosa 和整数映射的全端到端反向传播。缓存适配只应用关键点整体平移；原分句复制仍保留在前面已验证的完整组合模型中。DTW 配置中的帧间隔从原 50 Hz 的 0.02 秒适配为缓存 25 Hz 的 0.04 秒，投影权重保持恒等初始化。

每个新 checkpoint 除修音模型、优化器和调度器外，还包含：

- `alignment_model`：完整关键点＋DTW 初始权重；
- `alignment_config`：组合模型配置；
- `alignment_usage`：映射目录和离散预处理边界说明。

### 13.3 新增文件

| 文件 | 用途 |
|---|---|
| `make_pitchfix_subset.py` | 确定性三元组短音频子集 |
| `preprocess_timeshift_ext.py` | 复用生产特征提取器处理原始 timeshift_ext |
| `run_prepare_pitchfix_cache.sh` | 六卡特征、CPU mel、六卡 RVQ 缓存流水线 |
| `alignment_prior.py` | 关键点整体平移＋Hard-DTW 映射生成 |
| `pitchfix_dataset.py` | 映射 timeshift 特征／码、短窗口和 padding mask |
| `train_pitchfix.py` | 六卡 DDP 修音训练、验证、CSV 和 checkpoint |
| `pitchfix_config.yaml` | 独立训练配置 |
| `infer_pitchfix.py` | 自回归生成、VAE 解码和参考 WAV 输出 |
| `test_pitchfix.py` | 初始化、索引和真实三元组映射测试 |
| `run_train_pitchfix.sh` | GPU 2–7 启动及自动续训入口 |

`model.py`、`dataset.py`、`train_cur.py` 是当前 RVQ 工程的独立副本。旧生产 `train.py` 的优化器缩进问题没有复制到本轮训练；本轮使用 `train_cur.py` 中已修正的损失函数，并在新训练入口中显式执行每一步反向传播。

### 13.4 复现命令

```bash
cd /home/w-4090/projects/audio_edit/weight_init

# 1. 创建子集（已执行）
/home/w-4090/miniconda3/envs/audio_edit/bin/python make_pitchfix_subset.py

# 2. 准备原始 timeshift 的特征、mel 和 RVQ 缓存（已执行）
bash run_prepare_pitchfix_cache.sh

# 3. 生成关键点＋DTW 映射（已执行）
/home/w-4090/miniconda3/envs/audio_edit/bin/python -u alignment_prior.py \
  --workers 12

# 4. 新增测试
/home/w-4090/miniconda3/envs/audio_edit/bin/python -m unittest -v test_pitchfix.py

# 5. 两步六卡冒烟；必须使用独立 checkpoint 目录
CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 \
PYTORCH_ALLOC_CONF=expandable_segments:True \
/home/w-4090/miniconda3/envs/acestep/bin/torchrun \
  --nproc_per_node=6 --master_port=29547 train_pitchfix.py \
  --config pitchfix_config.yaml --warm-start --max-steps 2 \
  --ckpt-dir runs/pitchfix_smoke_20261105

# 6. 正式训练；若输出目录已有 latest.pt，脚本自动续训
nohup bash run_train_pitchfix.sh \
  > runs/pitchfix_kp_dtw_20261105/train.log 2>&1 < /dev/null &

# 7. 单样本自回归生成并解码 WAV
/home/w-4090/miniconda3/envs/acestep/bin/python -u infer_pitchfix.py \
  --config pitchfix_config.yaml \
  --ckpt runs/pitchfix_smoke_20261105/latest.pt \
  --out-dir runs/pitchfix_smoke_20261105/inference \
  --gpu 2 --readout proj
```

### 13.5 训练配置与运行记录

- 热启动：`models/audio_align_ace_rvq/ab_B2_1101_0957/latest.pt`，源 step 204501；
- 修音模型：161.9M 参数，8 层 encoder＋8 层 decoder；
- 窗口：8 秒／200 帧，所有目标 padding 均进入 mask；
- 每卡 batch 8，六卡有效 batch 48；
- 学习率 `5e-5`，预热 200 步，200 epochs 上限；
- 每 250 步保存 `latest.pt` 并在验证集评估；
- 正式训练目录：`runs/pitchfix_kp_dtw_20261105`；
- 正式训练 PID：`3652278`；日志：`runs/pitchfix_kp_dtw_20261105/train.log`。

首次正式运行已确认 6 个 rank 同时存在，物理 GPU 2、3、4、5、6、7 各占用约 4.4 GB。step 250 首次验证结果：

```text
loss=5.7707  code=4.7424  f0=0.9107  l2=0.2354
code_acc=0.0670  f0_acc=0.6439
```

训练仍在继续；上述只是首次验证记录，不代表最终效果。

### 13.6 验证结果与边界

- 4096 条关键点＋DTW 映射全部生成；
- 平均关键点整体平移：`0.1633545` 秒；
- 平均 DTW 代价：`0.5292407`；仅整体对齐的恒等映射代价：`0.7712898`；
- 4096 条中 DTW 代价不高于对应恒等映射的比例：100%；
- 新增 3 项测试全部通过，包含恒等投影、零初始化残差和真实 RVQ 映射一致性；
- 两步六卡冒烟的第 2 步 `ts_feat_proj` 更新量 L2 为 `0.00020044`，确认非零学习率下参数实际更新；
- 冒烟权重已对真实样本生成 127 帧 latent，并解码为 5.08 秒、48 kHz、双声道 WAV；波形为 `2×243840`，全部数值有限；
- 冒烟 WAV：`runs/pitchfix_smoke_20261105/inference/8d16177d91ca4c83d38823a5bbaeaa79_corrected.wav`。

DTW 代价下降不等于修音听感提升。当前尚未证明本轮训练优于原算法或未对齐基线；后续应固定比较验证集自由运行指标、解码音频和主观听感，不能把两步冒烟或单次 loss 下降当作质量结论。

## test_2 手动测试（2026-11-05）

对 `manual_test/test_2` 中 7 对真实音频（带 18 位时间戳的长文件名为被修音目标 `ot`，短文件名为旋律参考 `ts`）跑了完整推理链路：

1. `prepare_toolcall_pair.py`：前导静音裁剪 → Samoye 特征（ppg/vec/f0/mel，25 Hz）→ 原始波形关键点整体平移＋残差 → 缓存网格 Hard-DTW 离散映射 → RVQ 编码；
2. `infer_generic_pair.py`：加载 `runs/pitchfix_kp_dtw_20261105/latest.pt`，`feat_ts`=对齐后参考特征、`feat_ot`=目标特征，自回归生成（readout=proj），冻结 ACE-Step VAE 解码为 48 kHz 立体声 WAV；
3. `run_toolcall_test_2.py`：6 线程并行（GPU 2–7），按“参考短名 + 18 位时间戳”规则自动配对。

结果：7/7 成功，单条约 125–170 秒（墙钟）。全部输出波形数值有限。汇总（帧数 / 秒 / 关键点平移 s / 关键点段数 / DTW 代价 / 整体对齐代价 / 生成 voiced 比例）：

| 类别 | 目标 | 帧 | 秒 | kp 平移 | 段 | DTW | 整体 | voiced |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 节奏偏差音准正确 | 446255_261026114052019322 | 7430 | 297.2 | -0.19 | 3 | 0.3500 | 0.5385 | 0.455 |
| 节奏偏差音准正确 | 686815_261026114721010677 | 5951 | 238.0 | -0.25 | 4 | 0.3253 | 0.4972 | 0.292 |
| 节奏和音准都偏差 | 445425_261026120747018300 | 6467 | 258.7 | -0.16 | 5 | 0.4654 | 0.6185 | 0.855 |
| 节奏和音准都偏差 | 457790_261026120811012766 | 5796 | 231.8 | 0.02 | 7 | 0.4828 | 0.6538 | 0.003 |
| 节奏和音准都偏差 | 463294_261026120417008819 | 6849 | 274.0 | -0.68 | 2 | 0.3545 | 0.6671 | 0.805 |
| 节奏正确音准偏差 | 446351_261026111827021179 | 5849 | 234.0 | -0.07 | 4 | 0.3118 | 0.4942 | 0.200 |
| 节奏正确音准偏差 | 464315_261026114102012522 | 5611 | 224.4 | -0.17 | 2 | 0.3439 | 0.3914 | 0.603 |

输出目录：`manual_test/test_2_outputs/<类别>/<目标stem>/`，含 `{stem}_corrected.wav`、`metrics.json`、`ts_map.npy`、输入 WAV 等；总汇总 `manual_test/test_2_outputs/run_summary.json`。

注意：本次只证明任意音频对上的完整推理链路可运行、输出有限；DTW 代价与 voiced 比例是诊断量，不代表修音听感质量。457790 生成 voiced 比例仅 0.003，需要人工听感核对后再下结论。

## test_2 音质排查与分块推理（2026-11-05 第二轮）

首轮 7/7 输出有限但 446255 听感“全模糊、听不清人声”。在同一条音频上做了对照实验：

- **长度外推是糊的主因**：全长 7430 帧一次自由运行 vs 按 8 秒（200 帧，与训练 chunk 一致）分块生成、块间 0.4 s 交叉淡化。分块后生成 voiced 比例从 0.455 升至 0.776。
- **proj 读出远好于 hard**：hard（argmax 码字）自由运行下码字漂移劣化；soft/proj 期望 latent 更稳。proj 逐层投影回最近码字，近似 on-manifold。
- 主观排序（用户试听）：untrained_proj_chunk200 ≳ proj_chunk200 ≫ untrained_hard_chunk200 ≫ hard_chunk200。训练前后听感几乎无差别，说明当前模型训练增益有限，输出主要由特征 + 对齐 + 读出方式决定。

`infer_generic_pair.py` 新增 `--chunk-frames`（分块生成）与 `--tag`（输出命名）；`make_untrained_ckpt.py` 通过 seed+热启动回放重建逐位等价的未训练初始权重 `runs/pitchfix_kp_dtw_20261105/initial_untrained.pt`。

最终 7 对全部以 proj + chunk200 重跑完成（7/7，波形有限，voiced 0.70–0.85；457790 从全长生成的 0.003 修复到 0.701），输出 `manual_test/test_2_outputs/<类别>/<目标stem>/{stem}_corrected_proj_chunk200.wav` 与 `metrics_proj_chunk200.json`。

注意：voiced 比例与有限性仍是诊断量；最终质量结论以主观试听为准。

## Soft-DTW + 残差块对齐冒烟（2026-11-05）

验证“ppg/vec 进 DTW 前加可训练残差块、Soft-DTW 训练”的可行性。实现：`soft_dtw_res_align.py`（零初始化残差 MLP：ppg 1280→512→1280、vec 256→128→256 + vec_proj 256→1280，初始严格恒等；banded Soft-DTW 复用 `neural_dtw.soft_dtw`，带宽 75 帧=3 s，τ 1.0→0.1 退火）+ `train_soft_dtw_res.py`（缓存 4095 首，160 帧 chunk，batch 4，100 步）。loss = soft-DTW + λ·(1-cos 特征锚定)。

结果（τ=0.1 评估软代价 / 锚定余弦 / 与恒等基线硬映射一致率）：

| 配置 | 初始 soft-DTW | 终 soft-DTW | 终锚定 cos | 硬映射 exact / ±1帧 |
| --- | --- | --- | --- | --- |
| λ=0.1 | 0.589 | -0.161 | 0.357 | 0.757 / 0.886 |
| λ=1.0 | 0.589 | -0.032 | 0.643 | 0.536 / 0.611 |

结论：

- Soft-DTW 目标确实下降，残差块可训练、不数值爆炸；
- 但**仅对齐 loss 会把特征拉离原始 ppg/vec**：λ=0.1 时锚定余弦跌到 0.36，λ=1.0 也只能维持在 0.64，且梯度范数趋近 0（陷入“对齐代价低但特征已变性”的解）。这正是理论预判的对齐塌缩，定量证实了：残差块必须以**下游合成 loss 端到端**训练（或极强的特征保持约束），不能只用对齐目标；
- 硬映射与恒等基线的偏离没有 ground truth 可判定优劣，仅说明行为已改变，不足以证明对齐质量提升。

checkpoint：`runs/soft_dtw_res_smoke/latest.pt`（λ=0.1）、`runs/soft_dtw_res_anchor1/latest.pt`（λ=1.0）。

## f0 错位基线与 Soft-DTW 后验端到端修复（2026-11-05 第三轮）

**基线量化**（`f0_misalign_eval.py`，300 首/40346 浊音帧，冻结 keypoint+DTW 先验的 ts_map 替换 f0 vs ori f0）：中位偏差 0.51 半音；50.3% 帧 >0.5 半音；42.6% >1 半音；p90 达 12.6 半音；音符起始处中位 0.97 半音。voicing 100% 正确——错位全部来自时间对齐。→ `runs/f0_misalign_baseline.json`。

**端到端修复实验**（`train_f0_align.py`）：残差块（同第二轮架构）+ Soft-DTW 后验期望替换 f0，loss = 半音误差(浊音帧) + 0.01·soft-DTW + 0.1·特征锚定，τ 1.0→0.1 退火，160 帧 chunk，batch 4，100 步（create_graph 后验约 58 s/step）。后验用 soft-DTW 梯度实现（`soft_posterior`，dS/dC 即期望对齐矩阵）。

终评（固定验证 chunk，τ=0.1 后验期望 f0 vs ori f0）：

| 指标 | 恒等基线 | 训练后 | 变化 |
| --- | --- | --- | --- |
| 平均半音误差 | 3.533 | 2.566 | **-27%** |
| 中位半音误差 | 0.399 | 0.395 | 基本不变 |
| >0.5 半音帧占比 | 47.5% | 46.4% | -1.1pp |
| >1 半音帧占比 | 36.8% | 34.9% | -1.9pp |

结论：方向有效但幅度有限——长尾错位（均值 -27%）被压下来了，主体错位（中位、>0.5 半音占比）几乎没动。特征锚定余弦收敛在 0.69，残差块已有可见漂移。限制因素：(1) 仅 400 样本更新，训练量远不足；(2) 带宽 75 帧=3 s，对 p90 那种跨乐句错位（12 半音）根本不可达，需要先关键点粗对齐再细对齐；(3) 每步 58 s 的 Python DP 后验是吞吐瓶颈，正式上线需向量化/对角并行。

checkpoint：`runs/f0_align_e2e_smoke/latest.pt`。

## test_2 f0 对齐细化实测（2026-11-05 第四轮）

把 `runs/f0_align_e2e_smoke/latest.pt`（100 步 f0 保真训练）用于 test_2 全部 7 对：
`refine_map_local.py` 以 KP+DTW 先验映射为锚，在学习特征变换后的余弦代价上，±25 帧
带宽内做受限网格细调（单调硬 DP 出整数映射 + τ=0.1 软后验期望索引作诊断），输出
`ts_map_refined.npy`；`infer_generic_pair.py --map-file ts_map_refined.npy` 重新扭曲
参考特征/码后按 proj+8s 分块生成。

细化幅度（7 对平均绝对位移 1.6–7.1 帧，映射后参考 f0 变化均值 0.17–1.03 半音；
457790 最大，与其 DTW 代价最高一致）：

| 目标 | 帧数 | 平均位移(帧) | f0 变化均值(半音) | f0 变化最大(半音) |
| --- | --- | --- | --- | --- |
| 446255_261026114052019322 | 7430 | 3.6 | 0.50 | 31.8 |
| 686815_261026114721010677 | 5951 | 2.1 | 0.27 | 17.2 |
| 445425_261026120747018300 | 6467 | 5.0 | 0.47 | 12.2 |
| 457790_261026120811012766 | 5796 | 7.1 | 1.03 | 18.2 |
| 463294_261026120417008819 | 6849 | 1.6 | 0.17 | 26.0 |
| 446351_261026111827021179 | 5849 | 1.8 | 0.26 | 11.9 |
| 464315_261026114102012522 | 5611 | 2.8 | 0.33 | 24.2 |

输出 `manual_test/test_2_outputs/<类别>/<目标stem>/{stem}_corrected_f0refine.wav`，
7/7 波形有限，voiced 0.69–0.85。注意：细化映射的 f0 变化最大达 12–32 半音的帧是
细调把映射从错误乐句拉回的候选证据，但也可能是细调本身引入的误改，无 ground truth
可区分，须以 A/B 试听判断（对照同目录 `*_corrected_proj_chunk200.wav`）。

## RVQ 音质损失量化 + 纯 samoye 重合成路线（2026-11-05 第五轮）

**RVQ+VAE 编解码音质地板**（`rvq_quality_loss.py`，7 对目标音频；SI-SDR 越高越好，LSD 越低越好）：

| 目标 | VAE 往返 SI-SDR | +RVQ SI-SDR | VAE mel 相关 | +RVQ mel 相关 |
| --- | --- | --- | --- | --- |
| 446255 | 7.07 | 5.68 | 0.913 | 0.911 |
| 686815 | 9.27 | 7.47 | 0.905 | 0.903 |
| 445425 | 10.36 | 8.51 | 0.894 | 0.894 |
| 457790 | 9.49 | 7.72 | 0.874 | 0.872 |
| 463294 | 9.40 | 7.30 | 0.864 | 0.862 |
| 446351 | 12.01 | 10.17 | 0.773 | 0.766 |
| 464315 | 11.31 | 9.35 | 0.834 | 0.829 |

结论：**损失大头是 ACE-Step VAE 本身（往返仅 7–12 dB SI-SDR），16 层 RVQ 量化只再降约 1.4–1.9 dB，mel 相关几乎不动**。RVQ 路线输出还要叠加生成误差，编解码地板就是“模糊感”的主要来源；samoye SVC 路线（32 kHz，无 VAE）不吃这个损失。

**纯 samoye 重合成**（`samoye_resynth_refined.py`）：完全按 pitchfix 数据流——目标自身 ppg/vec/spk + 参考 f0 经 `ts_map_refined` 映射替换（100 Hz，覆盖 99.9% 帧）→ so-vits SVC 重合成，无任何 RVQ/VAE。7/7 完成，输出 `{stem}_samoye_refined.wav`（32 kHz int16）+ `samoye_stats.json`，特征/音高口径与 align_service 生产重合成入口一致。

**路线定案**：数据流保持 pitchfix 原样（目标 ppg/vec/spk + 替换 f0 → SVC 重合成），对齐步骤换为可导版本（Soft-DTW + 零初始化残差块，f0 保真 loss 端到端训练，见第三轮）；RVQ 路线退役为对照。

## test_bigtime 大时间差音频验证（2026-11-05 第六轮）

数据源：`manual_test/test_bigtime/{input,ref}/`，4 对约 35–38 s 音频，用户提示“时间差很大”。验证关键点对齐在小偏移范围内是否正常，不饱和。

**结论：4/4 全部成功，关键点平移均在 ±3 s 带宽内、无饱和**。实际全局偏移只有 −0.51 ~ −1.81 s（远小于 max_shift_sec=3.0），DTW 平均代价 0.41–0.49（与 test_2 七对同水平），说明该数据集的“时间差大”仍在现有关键点+DTW 捕获能力内。

| 对 | keypoint 平移(s) | DTW 代价 | 细化平均偏移(帧) | 细化后 >3帧 比例 | f0 覆盖 |
| --- | --- | --- | --- | --- | --- |
| 20261024_211521 | −0.61 | 0.479 | 1.94 | 18.6% | 99.9% |
| 20261024_211606 | −0.80 | 0.417 | 1.18 | 7.1% | 99.9% |
| 20261024_211650 | −1.81 | 0.494 | 2.71 | 14.6% | 99.9% |
| 20261024_211734 | −0.51 | 0.410 | 3.30 | 20.4% | 99.9% |

流程同 test_2：`prepare_toolcall_pair.py`（GPU 2–5 并行）→ `refine_map_local.py`（±25 帧细调）→ `samoye_resynth_refined.py`（纯 samoye SVC 重合成，32 kHz）。输出 `manual_test/test_bigtime_outputs/<stem>/<stem>_samoye_refined.wav`，本地副本 `test_bigtime_outputs_local/`。

## 正式上量训练（2026-11-05 第七轮）

**性能修复**：`soft_dtw` 原实现逐 cell Python 建图（160×160 chunk 约 2.6 万个张量 op），冒烟 100 步耗时 98 分钟（59 s/step），无法上量。新增 `fast_soft_dtw.py`：按反对角线向量化 + batch 维合并，与原实现**数值严格一致**（值误差 0，梯度误差 ~1e-6，5 种形状×3 种 tau 全验）。每步同时支持全 batch 一次 `autograd.grad` 取软对齐后验。

**训练入口**：`train_f0_align_e2e.py`——DataParallel 多卡 + 向量化 soft-DTW + 余弦学习率 + tau 退火。默认输出到 models 数据盘（`/home/w-4090/projects/audio_edit/models/f0_align_e2e/`，经 models 软链落到 nvme0n1p1）。

**启动配置**：`CUDA_VISIBLE_DEVICES=2,3,4,5,6,7`，8000 步，每卡 batch 16（等效 96），chunk 160 帧（6.4 s），lr 3e-4 余弦，anchor 0.1，w_softdtw 0.01，tau 1.0→0.1，每 250 步存 latest.pt，每 1000 步评测。实测 ~3.9 s/step，全程约 8.5 h。日志 `models/f0_align_e2e/train.log`。

**gitignore 更新**：仓库根 .gitignore 增加 weight_init 的数据中间文件与模型产物排除（pitchfix_data/、manual_test/、runs/、*.pt、*.npy、*.npz 等），脚本与文档保持可跟踪；`git add -n` 干跑确认无误。

## 2026-11-06 门控轮（cost-gate 及其 v2）

目标: 只修音用户唱歌, 用户谈话(语音)不修音并静音。

### v1 纯代价门控(失败)
- `frame_cost.py`: 训练好的 SoftDTWResAligner 输出逐帧代价(后验期望代价/带内最小代价),
  支持 path 参数(粗对齐 ts_map 作为 band 中心)与 want_min(带内最小代价)。
- `gate_model.py` CostGate: Conv1d(1,16,25)+GELU+Conv1d(16,16,1)+GELU+Conv1d(16,1,1)+sigmoid, 705 参数。
- `make_gate_dataset.py`/`train_gate.py`: 正例=同内容平移参考, 负例=TTS(MeloTTS 24 条),
  合成 clip 上 val acc 0.80 / frame AUC 0.876 / region AUC 0.906。
- **真实歌曲(446255, 100s 插 2.4s TTS)上失败**: 跑调唱歌与参考本身声学匹配差,
  与 TTS 语音的代价分布重叠甚至倒挂(期望代价 p50 0.25 vs 唱歌 0.15-0.32;
  带内最小代价 0.13 vs 0.197)。根因: "对不上"对跑调唱歌和外来语音同样成立。

### v2 多通道门控(f0+pd+代价)
- 输入通道 [log1p(f0), pd(crepe 周期性), c_min(带内最小 soft-DTW 代价)],
  主导信号是 f0/浊音度(唱歌=稳定浊音, 语音=浊音度低且抖动), 代价通道作辅助。
- `make_gate_dataset2.py`/`train_gate2.py`/`models/cost_gate2/best.pt`(1505 参数,
  f0/pd 用训练集均值方差标准化, scaler 存于 ckpt)。
- 训练: val acc 0.976 / frame AUC 0.993 / region AUC 0.997(447 样本, 正例唱歌窗 vs 负例 TTS 窗)。
- **真实 demo(gate_demo.py, --gate-ckpt models/cost_gate2/best.pt)**: 语音段 82% 帧被关闭
  (speech_region_open_frac 0.183), 唱歌段 78.5% 保持开放。
- 工程修复: target_input 48k 需先重采样到 32k 再拼接; 25Hz 门控掩码需插值到波形采样率
  (早期版本误用 min(len) 截断, 输出只剩 1 秒)。
- 保留项: 语音段约 18% 帧(高浊音元音)仍开放; 训练集无 mixed 过渡样本(clip 太短),
  可通过更长音频或专门构造混合样本来改善。

### v2 七首 test_2 全量测试(2026-11-06)
每首在约 40% 处插入不同 TTS 句子(2-3s), 统计门控开放率:

| stem | 类型 | 插入 | 语音段开放率 | 唱歌段开放率 |
|---|---|---|---|---|
| 445425 | 节奏和音准都偏差 | 103s tts_01 | 0.18 | 0.92 |
| 446255 | 节奏偏差音准正确 | 118s tts_02 | 0.36 | 0.78 |
| 446351 | 节奏偏差音准正确 | 93s tts_03 | 0.21 | 0.88 |
| 457790 | - | 92s tts_04 | 0.21 | 0.86 |
| 463294 | - | 109s tts_05 | 0.00 | 0.85 |
| 464315 | - | 89s tts_06 | 0.10 | 0.87 |
| 686815 | - | 95s tts_07 | 0.08 | 0.81 |

均值: 语音段开放 0.17(即 83% 语音帧被静音), 唱歌段开放 0.85。
结果目录: manual_test/v2_rerun/<stem>/gate_demo/(stats+gated_output+mixed_input),
本地备份 backup_20261106/gate7/。

### GatedAlignment 封装 + 11 首真实音频全量测试(2026-11-06)
- `gated_align.py`: 把 SoftDTWResAligner + CostGate 封装成单个 torch 模块
  GatedAlignment, forward(feat_tgt, feat_ref, path) -> gate_prob/c_exp/c_min/mask,
  全链路可导(differentiable=True 时 soft-DTW 后验 create_graph 回流,
  c_min 用 softmin 替代硬 min), 提供 gate_loss(BCE+边界屏蔽) 可联合训练。
  推理数值与 frame_cost 逐位一致(c_exp maxdiff=0, c_min softmin corr 0.958)。
- `run_gated_pipeline.py`: 推理流水线, 门控 ts_map -> samoye 修音 -> 关闭帧静音,
  输出 <stem>_gated_corrected.wav + 关闭段时间戳清单。
- 11 首 v2_rerun 音频(本身含少量真实谈话, 未插 TTS)结果:
  test_2 七首每首检出 5~27 个 0.6s+ 关闭段(open frac 0.82~0.93),
  20261024 四首纯唱歌检出 0 段(open 0.97~1.0, 无误杀)。
  产物在 manual_test/v2_rerun/<stem>/gated_run/, 本地备份 backup_20261106/gated11/。

## 2026-11-06 pitchfix 演示服务
目录 /home/w-4090/projects/audio_edit/pitchfix_service(纯 stdlib HTTP, 模仿 align_service):
- `pitchfix_server.py`: 端点与 align_service 对齐 —— GET / /health /status /job/<id>
  /audio/<id> /demo/peaks.json /demo/<name>.m4a(Range), POST /up/init|chunk|finish 分块上传,
  /submit2(JSON+upload ids+opts{gate})入队。单 worker 固定 GPU2, 子进程逐阶段执行,
  "[stage]" 行实时刷新进度。
- `run_pitchfix_job.py`: 每任务子进程 —— prep(prepare_toolcall_pair 特征+keypoint/DTW)
  -> refine(refine_map_local 残差精修) -> gate(GatedAlignment 可选) -> synth(samoye
  重合成) -> post(门控静音) -> result.wav。
- `web/index.html`: 原 align_service 页面改编 —— 高级选项 4 勾选框换成单选"开启门控
  (自动去除谈话段)"; demo 表换成 11 首(4 组: 节奏偏差音准正确/节奏和音准都偏差/
  节奏正确音准偏差/时间差很大), 三路同步试听(跑调输入/参考/无门控修音输出, m4a 预生成)。
- `setup_demos.py`: 从 v2_rerun 生成 web/demo 下 33 个 m4a + peaks.json。
- 启动: bash serve_4090.sh start [port](默认 18002, GPU2)。端到端已验证: 上传 446255
  (m4a)+参考 -> gate=1 -> 338s 完成, 输出 297s wav, 门控掩码正常。
