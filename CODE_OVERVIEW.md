# Vocal-Pitch-Correction 代码总览

> 2026-12-31 补充。参考 `src-path.md`（副本见 `docs/src-path.md`）从 p40 下载**自己写的代码**；不包含第三方源项目、权重、数据集、日志和缓存。

## 1. 代码来源与范围

下载自 p40（`mei_p40_server`，`42.81.219.227:65131`）两处：

| 源路径 | 本仓库位置 | 内容 |
|---|---|---|
| `/data/code/PythonProjects/pitchfix/` | `weight_init/`、`pitchfix_service/`、`script/`、`audio_align_ace/`、`audio_align_ace_rvq/`、`serve_pitchfix.sh` | 对齐/门控/多说话人/重合成/服务/数据预处理/RVQ-PitchDiT 研究代码 |
| `/data/nfs/xiaoyu/audio_edit/` | `audio_edit/` | RF-APC（`train_rfapc.py` 等）、PitchDiT engine、p40 对齐服务 |

**已排除（源项目 / 产物，不下载）**：
- 第三方源项目：`samoye/`（本仓库原有，whisper-vits-svc 改）、`SiFiGAN-main/`、`pitch_dit/acestep_src/`、OpenTune / PC-NSF-HiFiGAN
- 权重与数据：`*.pt` / `*.pth` / `*.npy`、`models/`、`uvr_models/*.pth`、`pitch_dit_data/`、`rfapc_corpus/`、`pitch_dit/engine/runs/`、`pitchfix_service/web/demo/`
- 其他：`logs/`、`__pycache__/`、`*.log`、`*.bak*`、`*.tar.gz`

参考文档 `src-path.md` 中提到的 `weight_init/svc_patch/diff_gate.py` 在 p40 上下载时未找到（`weight_init/` 下没有 `svc_patch/`）；其余有对应文件的模块均已下载。

## 2. 目录结构

```text
Vocal-Pitch-Correction/
├── README.md                      # 原有项目记录/需求（本次在末尾补充了总览入口）
├── CODE_OVERVIEW.md               # 本文档
├── pitchfix/                      # 原有：旧版 f0_replace 服务
├── samoye/                        # 原有：第三方 SVC 源项目（未改动）
├── weight_init/                   # 可导对齐、门控 v9、多说话人、重合成、训练脚本
│   ├── README.md                  # 对齐/门控/多说话人的详细设计与实验结果（37KB）
│   ├── neural_keypoint.py         # NeuralKeypointAligner
│   ├── neural_dtw.py              # NeuralDTWAligner / SoftDTW
│   ├── neural_pipeline.py         # NeuralAlignmentPipeline
│   ├── model.py / dataset.py / frame_cost.py / fast_soft_dtw.py / soft_dtw_res_align.py
│   ├── gate_model.py              # 门控 v9（25THz 帧级掩码链）
│   ├── gate_demo.py / make_gate_dataset*.py / train_gate*.py
│   ├── multispk.py                # 多说话人音色向量/聚类
│   ├── samoye_resynth_multispk.py / samoye_resynth_refined.py / sifigan_resynth.py / run_soft_f0.py
│   ├── hybrid_f0.py / octave_align.py / tempo_warp.py / refine_map_local.py
│   ├── train_f0_align_e2e.py / train_f0_align.py / train_alignment.py / train_cur.py
│   ├── pitchfix_config.yaml / pitchfix_dataset.py
│   └── *.json                     # 实验结果记录（小文件）
├── pitchfix_service/              # 新版修音服务（pitchfix_server.py 等）
│   ├── pitchfix_server.py
│   ├── run_pitchfix_job.py
│   ├── uvr_denoise.py / setup_demos.py / serve_4090.sh
│   ├── run_test11_hybrid.sh / run_test11_crepe0.sh
│   └── web/index.html
├── script/                        # 数据预处理 / 微调 / 修音脚本
│   ├── data_preprocess/           # audio_convert.py、audio_make_f0/timeshift/outtune*.py、run_*.sh、README*
│   ├── fine_tune/                 # ACE-Step LoRA 微调脚本与 checklist
│   ├── pitchfix/samoye_f0_tune.py # samoye 逐帧 f0 修音（f0curve/shift）
│   └── cut_audio_by_timestamp.py
├── audio_align_ace/               # ACE-Step 对齐/条件生成研究代码（配置、dataset、diffusion、解码）
├── audio_align_ace_rvq/           # RVQ 版对齐/PitchDiT 训练与推理代码（model.py、dataset.py、launch_*.sh 等）
├── serve_pitchfix.sh              # 修音服务启动脚本
└── audio_edit/                    # 来自 /data/nfs/xiaoyu/audio_edit
    ├── train_rfapc.py             # DecisionNet (RF-APC) 训练
    ├── rfapc_note_split_pilot.py / note_split.py / build_corpus.py / demo_rfapc.py / eval_rfapc.py
    ├── p40_align.py / align_server.py / p40_client.py / p40_selfcheck.py / serve_p40.sh
    ├── P40_DEPLOY.md              # p40 部署说明（旧版模型 step 193001）
    ├── f0_align.py / warp_all.py / verify_final.py / cmp_final.py / diag_*.py
    ├── configs/ / web/
    └── pitch_dit/
        ├── pd2_watch.sh / watchdog.sh
        └── engine/                # PitchDiT (ACE-Step turbo DiT) 训练/推理 engine
            ├── README.md          # 架构、数据制备、训练、11 首对照结果
            ├── setup_p40.md
            ├── pitchdit/          # dit_wrapper.py / f0_features.py / dataset.py / train.py
            ├── configs/           # pitchdit.yaml / pitchdit_b12.yaml / ...
            └── scripts/           # prepare/preencode/eval/tune_pipeline/samoye_with_f0 等
```

## 3. 模块 → 代码文件对照

| 环节 | 结构 | 代码文件（本仓库） | 训练入口 | 权重位置（p40，未下载） |
|---|---|---|---|---|
| 可导对齐 | `NeuralKeypointAligner`（零初始化残差头） + `NeuralDTWAligner`（恒等初始化 SoftDTW） → `NeuralAlignmentPipeline` | `weight_init/neural_keypoint.py`、`neural_dtw.py`、`neural_pipeline.py`、`model.py`、`fast_soft_dtw.py`、`soft_dtw_res_align.py` | `weight_init/train_f0_align_e2e.py`、`train_f0_align.py`、`train_alignment.py` | `/data/code/PythonProjects/pitchfix/models/f0_align_e2e/final.pt`（6.8 MB） |
| 门控 v9 | 25 THz 帧级掩码链（gate_mid、pd 否决、ASR 否决、保护区、包络平滑） | `weight_init/gate_model.py`、`gate_demo.py`、`gated_align.py`、`make_gate_dataset.py`、`make_gate_dataset2.py`、`pitchfix_config.yaml` | `weight_init/train_gate2.py`、`train_gate.py` | `/data/code/PythonProjects/pitchfix/models/cost_gate2/best.pt` |
| 可导门控 | `DifferentiableGate`（阈值→sigmoid、滑窗 min→min 池化、短岛闭运算、持续开运算） | `weight_init/svc_patch/diff_gate.py` **（p40 未找到，缺失）** | — | — |
| 多说话人 | 动态分段音色向量 / 3 说话人聚类版 | `weight_init/multispk.py`、`samoye_resynth_multispk.py`、`run_soft_f0.py`、`hybrid_f0.py`、`octave_align.py`、`tempo_warp.py`、`refine_map_local.py` | `weight_init/run_hybrid_tune.sh` 等 | — |
| 重合成 | SVC 重合成（samoye） → PC-NSF-HiFiGAN（OpenTune） → SiFi-GAN（MIT） | 包装/调用：`weight_init/sifigan_resynth.py`、`pitchfix_service/uvr_denoise.py`；samoye 为第三方源项目（未下载）；SiFi-GAN/OpenTune 为第三方源项目（未下载） | — | `/opt/data/opentune/models/pc_nsf_hifigan...`、`/opt/data/pfh/sif/` 等 |
| RF-APC | DecisionNet（Random Forest / APC 相关决策模型） | `audio_edit/train_rfapc.py`、`rfapc_note_split_pilot.py`、`note_split.py`、`build_corpus.py`、`demo_rfapc.py`、`eval_rfapc.py`、`baseline_key_snap.py` | `audio_edit/train_rfapc.py` | `/data/nfs/xiaoyu/audio_edit/rfapc_runs/v3_ft3/ckpt_latest.pt` |
| PitchDiT (Turbo) | ACE-Step 1.5 turbo DiT 热启动，连续 latent 修音（f0 cross-attn） | `audio_edit/pitch_dit/engine/pitchdit/{dit_wrapper.py,f0_features.py,dataset.py,train.py}`、`configs/`、`scripts/` | `pitchdit/train.py`（src-path 中写的是 `engine/train.py`，实际在 `pitchdit/train.py`） | `/data/nfs/xiaoyu/audio_edit/pitch_dit/engine/runs/pitchdit_b12/best.pt`；`/data/backup_mei4090/models/audio_align_ace_rvq/ckpts_phase3/latest.pt` |
| ACE-Step VAE | 冻结的 48k stereo VAE（64ch @25Hz） | `audio_align_ace_rvq/`（RVQ/VAE 训练与编码研究代码） | — | `/data/code/PythonProjects/pitchfix/models/ace-step/vae/` |
| SiFi-GAN | MIT 声码器 | `weight_init/sifigan_resynth.py`（包装）；`SiFiGAN-main` 源项目未下载 | — | `/data/nfs/xiaoyu/pfh/sif/sifigan_ck/model+stats/` |
| 修音服务 | FastAPI/HTTP 服务 | `pitchfix_service/pitchfix_server.py`、`run_pitchfix_job.py`、`web/index.html`；原有 `pitchfix/f0_replace_server.py` | — | — |
| 数据预处理 | 失真/特征/对齐缓存流水线 | `script/data_preprocess/`、`script/fine_tune/`、`script/pitchfix/samoye_f0_tune.py` | — | — |

## 4. 训练流程 + ckpt

| 模型 | 脚本 | 数据 | ckpt 位置（p40/4090） | 状态（src-path.md） |
|---|---|---|---|---|
| `f0_align_e2e` | `weight_init/train_f0_align_e2e.py` | 时间偏移版参考音频 | `/data/code/PythonProjects/pitchfix/models/f0_align_e2e/final.pt`（6.8 MB）；`/opt/data/backup_mei4090/models/f0_align_e2e/final.pt` | 在用 |
| `cost_gate2` | `weight_init/train_gate2.py` | 11 首 + TTS 构造语音 | `/data/code/PythonProjects/pitchfix/models/cost_gate2/best.pt`；`/opt/data/backup_mei4090/...` | 在用 |
| DecisionNet (RF-APC) | `audio_edit/train_rfapc.py` | `corpus_train.jsonl` (10,062) + `corpus_holdout.jsonl` (536) | `/data/nfs/xiaoyu/audio_edit/rfapc_runs/v3_ft3/ckpt_latest.pt`（60k 步训练中） | 进行（以实时为准） |
| PitchDiT (Turbo) | `audio_edit/pitch_dit/engine/pitchdit/train.py` | batch12 10,598 首 + VAE latent | `/data/nfs/xiaoyu/audio_edit/pitch_dit/engine/runs/pitchdit_b12/best.pt`；`/data/backup_mei4090/models/audio_align_ace_rvq/ckpts_phase3/latest.pt` | 在用 |
| ACE-Step VAE | — | — | `/data/code/PythonProjects/pitchfix/models/ace-step/vae/`；`/opt/data/backup_mei4090/...` | 在用 |
| SiFi-GAN | — | — | `/data/nfs/xiaoyu/pfh/sif/sifigan_ck/model+stats/` | 在用 |

## 5. 已有结果（数值 + 口径）

以下数值摘自随代码下载的 README（`weight_init/README.md`、`audio_edit/pitch_dit/engine/README.md`），仅作记录，**不代表当前线上效果**。

### 5.1 对齐模块等价性（`weight_init/README.md` §7）

- DTW 单独验证：3 组音频 × Whisper/HuBERT = 6 次，`f0_map`、20 ms→10 ms 映射、代价、最终 F0 写回全部一致；代价矩阵最大误差 `5.96e-7`。
- 关键点单独验证：30 组真实音频全部通过，11 组触发非零整体平移；逐采样点波形误差 0。
- 完整串联：3 组 × 2 特征 = 6 次，每次 13 项检查全部通过；代价矩阵最大误差 `5.36e-7`。

### 5.2 训练冒烟与三元组修音（`weight_init/README.md` §11、§13）

- 交替模式冒烟（`0001.wav`）：DTW/Soft-DTW loss `0.553984`；`dtw.proj.weight` L2 更新量 `1.278872`。
- 关键点模式冒烟（`0013.wav`）：损失 `-0.077612`；整体残差头权重 L2 更新量 `0.002646`。
- 三元组修音（4096 条映射）：平均关键点整体平移 `0.1633545 s`；平均 DTW 代价 `0.5292407`，恒等映射 `0.7712898`；DTW 代价不高于恒等映射的比例 100%。
- 正式训练 step 250 首次验证：`loss=5.7707 code=4.7424 f0=0.9107 l2=0.2354; code_acc=0.0670 f0_acc=0.6439`（首次验证，不代表最终效果）。

### 5.3 test_2 完整推理（`weight_init/README.md`）

- 7 对真实音频：7/7 成功，单条约 125–170 s。
- 首轮问题：446255 全长自由运行听感模糊；改为 **proj 读出 + 8 s（200 帧）分块 + 0.4 s 交叉淡化** 后，voiced 比例 0.70–0.85；457790 从 0.003 修复到 0.701。
- 主观排序（用户试听）：`untrained_proj_chunk200 ≳ proj_chunk200 ≫ untrained_hard_chunk200 ≫ hard_chunk200`；训练前后听感几乎无差别。
- **口径**：voiced 比例与波形有限性只是诊断量，不代表修音听感质量。

### 5.4 PitchDiT（`audio_edit/pitch_dit/engine/README.md`）

- `pitchdit_b2`：batch1 5500 首，90k 步，best `0.19717@76k`。
- `pitchdit_b12`：batch1+2 合并 10,598 首，`t_sampler=wide`，90k 步（在训）。
- 同一条 f0（soft-DTW + rmvpe + octave adapt）下 11 首三后端对照（vs `f0_target` 中位）：

| 后端 | 中位误差 |
|---|---:|
| 用户原声 | 275 c |
| dit（median 拍平条件） | 233 c |
| dit（prepitch：WORLD 先按目标 f0 重合成，dit 只精修） | 48 c |
| samoye so-vits（注入同一条 f0） | **7.6 c** |

结论：对齐/f0 本身没问题；b2 的 DiT 从拍平条件逐帧重建旋律能力不足（数据/步数/t 分布），`prepitch` 绕道可用；b12 训完后重跑对照。

### 5.5 RF-APC

- `src-path.md` 记录：训练集 `corpus_train.jsonl` 10,062 条 + `corpus_holdout.jsonl` 536 条；`v3_ft3` 正在 60k 步训练。**当前进度以 p40 实时状态为准**（本次未连 p40 复核）。

## 6. 运行入口与环境

- **p40 对齐服务**：`audio_edit/serve_p40.sh`（start/stop/status/logs）、`audio_edit/p40_align.py`、`audio_edit/align_server.py`；部署细节见 `audio_edit/P40_DEPLOY.md`。p40 用 conda env `diffpitcher`（`/home/xiaoyu/anaconda3/envs/diffpitcher/bin/python`），fp32。
- **修音服务（新）**：`pitchfix_service/pitchfix_server.py`，日志/启动见 `pitchfix_service/serve_4090.sh`、`run_test11_*.sh`。
- **修音服务（旧）**：`pitchfix/f0_replace_server.py`，启动方式见仓库原 `README.md`。
- **PitchDiT 训练**（p40）：

```bash
cd audio_edit/pitch_dit/engine
screen -dmS pitchdit bash -c 'CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 \
  /home/xiaoyu/anaconda3/envs/diffpitcher/bin/python -m torch.distributed.run \
  --nproc_per_node=7 -m pitchdit.train --config configs/pitchdit_b12.yaml'
```

- **RF-APC 训练**：`audio_edit/train_rfapc.py`；数据与 ckpt 见上表。
- **权重说明**：所有 `.pt` / `.pth` / `*.npy` 均未包含在本仓库；需要时从 p40 的 `/data/code/PythonProjects/pitchfix/models/`、`/data/nfs/xiaoyu/audio_edit/...` 或备份机 `/opt/data/backup_mei4090/` 获取。

## 7. 已知缺失 / 注意

1. `weight_init/svc_patch/diff_gate.py`（可导门控）在 p40 上未找到；`src-path.md` 中指向的 `/opt/data/backup_mei4090/` 在 p40 上不存在（可能在 4090，当前 4090 60022 端口不可达）。
2. `pitch_dit/engine/train.py` 实际路径是 `audio_edit/pitch_dit/engine/pitchdit/train.py`。
3. 本仓库原有 `pitchfix/` 是旧版服务代码；新增的 `pitchfix_service/` 是 p40 上的新版服务，二者不是同一目录。
4. `samoye/`、`SiFiGAN-main`、`acestep_src` 等为源项目，未改动/未新增；`uvr_models/` 只有权重文件，未下载。
5. `script/data_preprocess/` 与 `weight_init/README.md` 中的路径大量写死 `/home/w-4090/projects/audio_edit`（4090）；在 p40 上由 `P40_DEPLOY.md` 的 `fix_paths_p40.sh` 改写为 `/data/nfs/xiaoyu/audio_edit`。

## 8. 检查点下载（Hugging Face）

权重仓库：https://huggingface.co/karl-wang/Vocal-Pitch-Correction

| 文件 | 链接 |
|---|---|
| f0_align_e2e | https://huggingface.co/karl-wang/Vocal-Pitch-Correction/blob/main/f0_align_e2e/final.pt |
| cost_gate2 | https://huggingface.co/karl-wang/Vocal-Pitch-Correction/blob/main/cost_gate2/best.pt |
| DecisionNet (RF-APC) | https://huggingface.co/karl-wang/Vocal-Pitch-Correction/blob/main/rfapc/v3_ft3/ckpt_latest.pt |
| audio_align_ace_rvq | https://huggingface.co/karl-wang/Vocal-Pitch-Correction/blob/main/audio_align_ace_rvq/latest.pt |
| PitchDiT (Turbo) b12 | https://huggingface.co/karl-wang/Vocal-Pitch-Correction/blob/main/pitch_dit/pitchdit_b12/best.pt |
| PitchDiT (Turbo) b2 slim | https://huggingface.co/karl-wang/Vocal-Pitch-Correction/blob/main/pitch_dit/pitchdit_b2/best_slim.pt |
| ACE-Step VAE | https://huggingface.co/karl-wang/Vocal-Pitch-Correction/blob/main/ace-step/vae/diffusion_pytorch_model.safetensors |
| ACE-Step VAE config | https://huggingface.co/karl-wang/Vocal-Pitch-Correction/blob/main/ace-step/vae/config.json |
| SiFi-GAN | https://huggingface.co/karl-wang/Vocal-Pitch-Correction/blob/main/sifigan/sifigan_libritts-r-clean+nus-48e_checkpoint-1000000steps.pkl |
| SiFi-GAN stats | https://huggingface.co/karl-wang/Vocal-Pitch-Correction/blob/main/sifigan/libritts_r_clean+nus-48e_train_no_dev.joblib |
| SaMoye SVC 基础权重 | https://huggingface.co/karl-wang/SaMoyeSVC |
| SaMoye 扩展训练权重 | https://huggingface.co/karl-wang/SaMoye-SVC-expand-train-jxb |

也可以一次 clone 整个仓库：

```bash
git lfs install
git clone https://huggingface.co/karl-wang/Vocal-Pitch-Correction
```

