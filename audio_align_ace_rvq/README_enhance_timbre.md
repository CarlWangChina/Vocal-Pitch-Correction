# enhance_timbre.py — 音色增强训练（独立脚本）

把 RVQ decoder 接在模型输出后面、用 samoye 的 spk encoder 计算输出音色，
以「更接近跑调音频(other-tune)音色、远离节奏偏移(timeshift)音色」为目标的**独立**
训练脚本。不改 `train.py` / `dataset.py` / `model.py`，与主训练完全并行、互不干扰。

```
模型输出 ──soft 读出──> latent(B,T,64) ──VAE decoder──> 波形(48k)
   └─ 这一整条链可微（已实测梯度回传到 transformer）        │
                                                      重采样 16k + mel(与 samoye 逐位一致)
                                                            │
                    LSTM spk encoder(冻结) ──> e_out(256)   │
                                                            ▼
        L = relu( cos(e_out, e_neg) - cos(e_out, e_pos) + margin )
            pos = 跑调音频(audio_outtune)   neg = 节奏偏移(audio_timeshift)
        + ce_weight · 原 RVQ/f0 CE 锚（防止对齐能力退化）
```

## 多卡（8×4090 DDP）

`--dist` 走 DDP 路径（由 `run_enhance_ddp.sh` 用 `torchrun --nproc_per_node=8` 启动）：

```bash
# 推荐入口(独立 ckpt 目录 / 日志 / CSV, setsid 脱离 ssh)
NPROC=8 STEPS=2000 BATCH=1 bash run_enhance_ddp.sh
```

跨卡是**一个大 batch**（有效 batch = `BATCH × NPROC`），不是 8 个独立 run：模型在所有
rank 载入同一份权重后由 DDP 包裹，梯度在 backward 时 all-reduce。

实测（8×4090，BATCH=1，2000 步）：**11.3G/卡、~0.58s/步、19.6 分钟**；同一 held-out
集（n=200, seed=777）与单卡版对比 —— `gap +0.3951`（单卡 +0.3976）、
`cos(out,pos) 0.6605`（0.6605 vs 0.6690）、`ce 5.0504`（5.0486），两版基本一致。

DDP 实现要点（都是踩过的）：
- 前向走**未包裹**的模块（`net = model.module if isinstance(model, DDP) else model`）：
  DDP 的 all-reduce 挂在参数自身的 backward hook 上，`loss.backward()` 就会同步，
  不需要走 `DDP.forward`。这样 `_hidden(...)` / `heads_forward(...)` 调用点不用改。
- ckpt 存 `raw.state_dict()`（去掉 `module.` 前缀）且**只由 rank0 写**：1.9GB/次 × 8 rank
  并发写会互相覆盖。校验：没有任何 key 以 `module.` 开头（实测 283 键、0 条）。
- 日志 / CSV / eval **只在 rank0** 做，否则文件被 8 个 writer 交错写。
- `DistributedSampler` + 每个 epoch 调 `sampler.set_epoch(epoch)`；不调则各 rank 每轮同序。
- running mean 要按**各 rank 当步实际样本数**加权（`pack["feat_ts"].shape[0]`），不能除以
  `log_every`；且这个 batch 大小变量在 `timbre_metrics` 里是局部变量，训练循环里直接引用会
  `NameError`（不是静默算错，会直接崩）。
- 收尾 `dist.barrier()` + `dist.destroy_process_group()`，否则报 NCCL 资源泄漏警告。

## ⚠️ 先读这条：目标方向取决于 neg 取哪个目录（已实测）

在把这条 loss 当真之前，必须知道测出来的事实。用**训练同一批窗口**、同一套
spk encoder 度量 `gap = cos(e_ori, e_pos) - cos(e_ori, e_neg)`：

| neg 目录 | 数据 | cos(ori,pos) | cos(ori,neg) | gap 均值 | gap>0 占比 | 符号检验 |
|---|---|---|---|---|---|---|
| `audio_timeshift` | md5 时代（同歌手，只拉伸） | 0.9639 | 0.9724 | **-0.0086** | **26.0%** | z=-8.31 |
| `audio_timeshift` | phase4 新数据（同歌手，只拉伸） | 0.9363 | 0.9053 | +0.0311 | 61.3% | z=+3.93 |
| **`audio_timeshift_svc`** | **phase4 新数据（换音色）** | 0.9363 | **0.3317** | **+0.6046** | **100.0%** | **z=+17.32** |

（前两行 n=300，10s 目标窗；第三行同批 id 同 span。复现：`probe_enh_neg.py`）

`e_ori` 是模型训练要复刻的目标，也就是「输出本该有的音色」。结论：

1. **取 `audio_timeshift_svc` 作 neg 时，音色轴 100% 干净**（gap>0 300/300，z=+17.32）：
   svc 版本是「时间偏移 + **换成别人音色**」，与 ori 的嵌入余弦只有 0.33（而 ori↔outtune
   是 0.93），差异远大于度量噪声。此时 `L = relu(c_neg - c_pos + m)` 的梯度方向在样本间
   完全一致，是一个**可学的音色轴**。
2. 取旧的 `audio_timeshift` 作 neg 就不可靠：md5 数据上是**负方向**（gap 74% 为负），
   phase4 数据上勉强转正（z=+3.93, gap>0 仅 61%）—— 因为 ori/timeshift/outtune
   同源同歌手，差别只是移调/拉伸造成的谱包络扰动，落在度量噪声量级。
3. 所以**必须用 `timeshift_svc` 作 neg**；这也正是 phase4 数据构造（ts 槽换
   timeshift_svc）的设计目的：让音色差由数据构造保证，而不是靠 loss 去凑。

**启动时的 `[baseline]` 诊断**会打这三行，n<32 会打 WARNING（小样本符号不可信：
实测 n=8 给 +0.10、n=300 给 -0.03），请用 `--baseline-samples 300`。

## 快速开始（phase4 数据 + 从 phase3 模型热启动）

```bash
source /home/w-4090/miniconda3/etc/profile.d/conda.sh && conda activate acestep
cd /home/w-4090/projects/audio_edit/audio_align_ace_rvq

# 推荐: 用编排脚本(独立 ckpt 目录 / 独立日志 / 独立 loss CSV, setsid 脱离 ssh)
STEPS=2000 bash run_enhance_timbre.sh

# 等价的裸命令
CUDA_VISIBLE_DEVICES=0 python -u enhance_timbre.py \
  --config config_phase4.yaml \
  --ckpt /home/w-4090/projects/audio_edit/models/audio_align_ace_rvq/ckpts_phase3/latest.pt \
  --ckpt-dir /home/w-4090/projects/audio_edit/models/audio_align_ace_rvq/ckpts_enhance \
  --pos-dir data/audio_outtune --neg-dir data/audio_timeshift_svc \
  --ori-dir data/audio_ori_old \
  --steps 2000 --batch-size 1 --workers 8 --baseline-samples 300
```

- **`--neg-dir` 必须是 `data/audio_timeshift_svc`**（换过音色的），不是 `audio_timeshift`
  （同歌手拉伸）—— 见上面方向实测表。
- **`--ori-dir` 用 `data/audio_ori_old`**：目录里 m4a/mp3 混放（实测 14224 + 2751），
  脚本按扩展名自动定位；硬编码 `.m4a` 会把 2751 首的 ori 静默当缺失。
- **ts 槽 cache 走 `config_phase4.yaml` 的 `data.ts_route: timeshift_svc`**；
  老 config（phase3）没有这个键会退回 `timeshift`。
- 必须用 **acestep** env：VAE decoder 要 `diffusers`；`audio_edit` env 没有它。
  脚本里 spk 侧全部用自带的 torch 实现，所以**运行时不需要 librosa**
  （mel 基矩阵预存为 `spk_mel_basis.npy`）。
- 单卡运行，**不需要 torchrun / 多卡**：这是微调，实测 9.3G 显存、~0.6s/步。
- `--ckpt-dir` 必须与主训练分开（脚本默认 `ckpts_enhance`）。

## 实测数据

| 项 | 值 |
|---|---|
| 显存峰值 | 9.3G（batch=1，含 VAE 解码 + 反向） |
| 步时 | ~0.6s/步（2000 步约 20 分钟；首步含 cuDNN 预热稍慢） |
| 可用 id | **16681 train / 168 val**（16975 个里剔除音色目标不齐与整曲 <90s 的，2026-10-11 实测） |
| 30s 整窗解码 | **放不进 24G**（第一级 block 128ch×1.44M 单张张量即 737MB，前向就 OOM） |
| 音色目标解码段 | 窗口尾部 **10s**（`--timbre-span-frames 250`） |

因此音色项只解码窗口**尾部 10s**（`--timbre-span-frames 250`），并用
`torch.utils.checkpoint` 对 decoder **逐 block** 做梯度检查点
（实测 19.8G → 7.3G）。音色是长时统计量，samoye 自己的 `compute_embedding` 也只取
10 个 4s 窗再平均，10s 足够代表；梯度照样回传到该段 latent 及上下文。

## 关键实现点（都是踩过的坑）

- **mel 必须逐位复刻 samoye**：`AudioProcessor.melspectrogram` 走 librosa（numpy，不可微），
  这里用 `torch.stft` + 预存 mel 基矩阵重写，并复刻了 `sound_norm → trim_silence →
  preemphasis(0.98) → 20·log10 → range 归一化（-20、/100、×8-4、clip±4）`。
  校验：与 `AudioProcessor.melspectrogram` 逐帧对比 **max|Δ|=3.2e-4**（13042 帧），
  最终 embedding **cos=1.000000**。注意 `load_wav` 是**先 trim 再 norm**，顺序不能反。
- **必须用真余弦，不能点积**：`compute_embedding(infer=True)` 返回的是 10 个**已归一化**
  窗向量的**均值**，范数 ≈0.63。直接点积会把一个真实的 1.0 匹配算成 **0.40**（我第一版
  校验就栽在这）。统一用 `F.cosine_similarity`。
- **cuDNN RNN 反向只在 train() 模式可用**：`inference()` 带 `@torch.no_grad` 且有
  cuDNN 限制，可微路径要手动 `layers()` + `normalize(d[:,-1])`，并在 `grad=True` 时临时
  `train()`（该网络无 dropout/BN，train/eval 前向数值完全相同，实测 max|Δ|=0）。
- **短歌必须剔除**：窗口会贴到曲尾，段解码拿不到样本 → 音色目标变成零填充垃圾（会静默
  毁掉这一项）。`min_sec = 3 × chunk_s`，并在缺失时跳过该样本的音色项而不是喂零。
- **id 时长过滤要并发**：串行 `ffprobe` 1.6 万首要 ~7 分钟（脚本启动像卡死），
  64 线程只要 ~10s（实测 3ms/文件）。
- **音色目标长度必须与解码段对齐**：解码的是窗口尾部 10s，目标就得取同一段 10s；
  早期版本拿 30s 目标去比 10s 输出，比出来的不是同一个量（实测 cos(pos,neg)
  0.9482(30s) → 0.9121(10s)，对齐后区分度明显更好）。
- **`abs` 式 hinge 在本任务会永久饱和**：余弦都在 0.93~0.97，`relu(c_neg-0.3)` 恒等于
  0.6 满强度推。故默认 `--loss-mode rank`：`relu(c_neg - c_pos + m)`，自适应量级。
- **baseline 小样本会给出错误符号**：n=8 得 +0.106，n=300 得 -0.030（同一批数据）。
  脚本对 n<32 会打 WARNING，请用 `--baseline-samples 300` 复核。
- **确认 ckpt 的 step**：phase3 `latest.pt` 存的是 **193001**（保存时的 global_step），
  不是 193000，属正常。

## 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--steps` | 1000 | **本次**训练步数（非绝对值；本脚本解析与 train.py 的 `--max-steps` 语义不同） |
| `--batch-size` | 1 | 每首都要解码 10s 波形，B=2 在 24G 上余量太小（实测） |
| `--loss-mode` | rank | `rank`=hinge(c_neg-c_pos+m)；`abs`=(1-c_pos)+neg_w·relu(c_neg-neg_margin) |
| `--rank-margin` | 0.10 | rank 模式间隔 |
| `--spk-weight` | 1.0 | 音色项总权重 |
| `--neg-weight` / `--neg-margin` | 0.5 / 0.3 | 仅 `abs` 模式 |
| `--ce-weight` / `--f0-weight` / `--l2-weight` | 1.0 / 1.0 / 0.5 | 原 RVQ/f0 CE 锚（防对齐退化；`--ce-weight 0` 即纯音色） |
| `--timbre-span-frames` | 250 | 音色项解码的 latent 帧数（25Hz，250=10s） |
| `--pos-dir` / `--neg-dir` / `--ori-dir` | `data/audio_outtune` / `data/audio_timeshift` / `data/audio_ori` | 音色来源；**phase4 应传 `data/audio_timeshift_svc` 作 neg、`data/audio_ori_old` 作 ori**；ori 仅用于 baseline 诊断，空串=关 |
| `--ts-route` | 取 config 的 `data.ts_route` | ts 槽的 cache 子目录名（phase4 = `timeshift_svc`，老 config 退回 `timeshift`） |
| `--loss-csv` | `ckpt_dir/loss_curve_enhance.csv` | loss 曲线 CSV（train 行含 spk/ce/f0/acc/lr，val 行含 cos_pos/cos_neg/gap） |
| `--baseline-samples` | 64 | 启动时先跑多少样本的方向诊断（>0 才跑；建议 300） |
| `--lr` / `--min-lr` / `--warmup-steps` / `--weight-decay` | 5e-5 / 1e-6 / 50 / 0.01 | |
| `--save-every` / `--eval-every` / `--log-every` | 200 / 100 / 10 | |
| `--workers` / `--gpu` / `--seed` / `--ffmpeg` | 8 / 0 / 0 / ffmpeg | |

## 产出

- `--ckpt-dir/latest.pt` 与 `enh<step>.pt`：含 `model` / `optimizer` / `scheduler` /
  `step` / `base_step` / `enhance_args`。model 就是 `RvqAlignModel`，
  可用 `train.py` 的加载方式直接读。
- 日志里的 `[baseline]`（方向诊断）与 `eval step`（`cos(out,pos)` / `cos(out,neg)` / gap）。

## 依赖的两个一次性产物

| 文件 | 生成方式 | 说明 |
|---|---|---|
| `spk_mel_basis.npy` | `make_spk_mel_basis.py`（audio_edit env） | `librosa.filters.mel(16000, 1024, 80, 0, 8000)`，形状 (80,513)；校验脚本同时跑 |
| samoye spk 权重 | 复用 `samoye/speaker_pretrain/best_model.pth.tar` | 直接 `torch.load`（不 import samoye，避免 librosa 依赖） |

## 校验

```bash
# acestep env: 梯度穿透 + 两条路径数值一致 + 冻结检查
CUDA_VISIBLE_DEVICES=0 python verify_enhance.py     # A/C 段
# audio_edit env: 与 samoye 参考实现对拍
CUDA_VISIBLE_DEVICES=0 python verify_enhance.py     # B 段
# 大样本方向诊断
CUDA_VISIBLE_DEVICES=0 python eval_baseline.py
```

实测结果：梯度可达 `ts_feat_proj`(|g|=21.0)、`enc_layers[0].self_attn.q_proj`(|g|=0.14)、
`rvq_heads[0]`(|g|=46.0)；两条 spk 路径 max|Δ|=0；与 samoye 参考 cos=1.000000。
