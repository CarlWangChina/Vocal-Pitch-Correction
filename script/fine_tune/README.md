# ACE-Step 单机多卡 LoRA 微调

一个独立的训练脚本 `train.py`，通过 YAML 配置四个数据集路径，先做四文件配对，再按歌词时间戳切片，最后用 LoRA 做单机多卡微调。

## 数据对应

| YAML 字段 | 默认目录 | 内容 |
|-----------|----------|------|
| `structure_audio` | `data/audio_svc` | 结构音频（内容/结构，`src latents` → FSQ tokenize → context） |
| `timbre_audio` | `data/audio_outtune` | 音色音频（timbre encoder 的 reference audio） |
| `target_audio` | `data/audio_ori` | 目标音频（flow-matching 真值 x0） |
| `lyric` | `data/lyric` | 歌词（带时间戳的 `.ksc`） |

- **配对**：以 `target_audio`（`audio_ori`）为主键，四个文件任意一个缺失就跳过该数据点。
- **切片**：按 `.ksc` 每行 `karaoke.add('开始','结束','[字][字]...',...)` 的时间戳，对三份音频各自切片，每个切片 = 一条训练数据，与该切片歌词一起训练。`[MM]` 间奏行默认跳过。
- **结构音频配对**：每个 epoch 取第 `epoch % N` 个结构文件（`audio_svc/{id}/{ref}.m4a`，每个 id 一个目录含约 N 个变体），保证每个结构变体都被用到（round-robin）。

只有注入 DiT decoder 的 LoRA 适配器被训练，其余参数全部冻结。

## 流程（两阶段）

### 1) 预处理（VAE 编码 + 歌词切片 → `cache/*.pt`）

```bash
cd /home/w-4090/projects/audio_edit/script/fine_tune
torchrun --nproc_per_node=8 train.py --config config.yaml --preprocess
```

每张卡负责 `songs[rank::world_size]` 分片，编码 target / timbre / 全部 structure 变体并解析歌词，写到 `cache/{id}.pt`。缓存总量约几十 GB（结构变体占大头），可多次断点续跑（已存在的 `.pt` 会跳过）。

### 2) 训练（DDP + LoRA）

```bash
torchrun --nproc_per_node=8 train.py --config config.yaml
```

单卡直接 `python train.py --config config.yaml`（`WORLD_SIZE=1` 自动降级单进程）。

**长时间跑建议用 `tmux` 挂后台**，避免 SSH 断连把训练连带杀掉（上次 6 小时训练就是被断连的
SIGHUP 中断的）：

```bash
tmux new -s finetune
cd /home/w-4090/projects/audio_edit/script/fine_tune
torchrun --nproc_per_node=8 train.py --config config.yaml 2>&1 | tee nohup.out
# Ctrl+b 再按 d 脱离；tmux attach -t finetune 回来
```

**启动前先做计划预检**（不加载模型，秒出结果）：

```bash
python train.py --config config.yaml --info
```

### 训练/验证集划分 + 定期验证 + 指标 CSV

训练启动时按 `val_split` 比例把歌曲随机分成训练/验证集（`val_seed` 固定种子，可复现），
每隔 `eval_every` 个 optimizer step 在验证集上评估一次（`eval_limit` 限制每次评估的歌曲数，
控制开销）。所有指标写入 `output/metrics.csv`（列 `step,train_loss,val_loss`）：

| 配置键 | 默认 | 说明 |
|--------|------|------|
| `val_split` | 0.1 | 验证集占比（0 表示不划分） |
| `val_seed` | 1234 | 划分随机种子 |
| `eval_every` | 200 | 每 N 个 optimizer step 评估一次 |
| `eval_limit` | 40 | 每次评估最多验证多少首歌（null=全量；全量 394 首约 7~8 分钟，40 首约 40 秒） |
| `log_every` | 50 | 每 N 个 optimizer step 写一次 train loss |
| `metrics_file` | metrics.csv | 指标 CSV 文件名 |
| `save_every_steps` | 500 | 每 N 个 optimizer step 存一次 checkpoint（防中断丢进度） |

多卡训练时各 rank 按「段数最少的 rank」截齐每 epoch 的片段数（drop-to-min），保证各 rank
的 `backward()` 次数一致，DDP 梯度 allreduce 才能同步；验证只在 rank0 本地前向 + `dist.barrier()`
同步，避免评估期间其它 rank 前向/反向错步。

## 依赖

- 已部署 ACE-Step（`acestep` 包可导入），环境里需有 `peft`、`pyyaml`。
- 音频解码统一走 `ffmpeg` 子进程（服务端 `/usr/bin/ffmpeg`，支持 mp3 / m4a(AAC) / flac / wav），不依赖 `torchcodec` 或 `soundfile`。

## 输出

LoRA adapter 保存到 `output/`（PEFT 格式，`save_pretrained` 到 `output/adapter/`）。两类 checkpoint：

- 每 `save_every` 个 epoch 存一份 `output/epoch_N/`；
- 每 `save_every_steps` 个 optimizer step 存一份 `output/step_N/`（防中断丢进度）。

用 `PeftModel.from_pretrained` 或 ACE-Step 的配套加载逻辑加载。每次验证会在日志打印耗时（如「验证 40 首歌 / 1900 段，耗时 41.2s」），据此可调 `eval_limit`。

## 规模提示

3945 首歌 × 平均 ~47 个歌词切片 ≈ 18.5 万条训练数据。训练阶段按 `batch_size` 把多个切片打包成一个 batch（长度不一会自动 pad 到 batch 内公共长度，`attention_mask` 标记 padding），一次前向处理多条，显著提升吞吐。`grad_accum` 现在按 batch（而非逐段）累积。建议先用 `--limit`（暂未实现，可先用少量 id 或调低 `epochs`）跑通，再放全量。
