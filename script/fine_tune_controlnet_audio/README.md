# ACE-Step 单机多卡 ControlNet 微调（控制条件 = audio_svc VAE latent）

与 `script/fine_tune/` 共享同一套四文件配对数据和主模型，但训练方式从 **LoRA** 换成
**ControlNet**：

- 冻结整个主模型（`AceStepConditionGenerationModel`），训练一个 **ControlNet 分支**；
- 新引入的控制条件是 `control_audio` 的 **VAE latent**（默认 = 结构音频 `audio_svc`），
  通过可训练分支 + 零卷积（zero-conv）注入冻结 DiT 的每一层残差流；
- `control_audio` 可以在 config 里改指向其它目录（**允许换数据**）。

## 与 fine_tune 的关系

| | fine_tune | fine_tune_controlnet_audio |
|---|---|---|
| 数据 | 四文件配对 | 四文件配对（相同） |
| 主模型输入 | text/lyric/timbre/src_latents | **完全一致** |
| 主模型输出 | flow 预测（`diffusion_loss`） | **完全一致** |
| 训练什么 | LoRA（q/k/v/o_proj） | **ControlNet 分支**（DiT 层拷贝 + zero-conv） |
| 新增控制条件 | 无 | audio_svc VAE latent（可换） |

主模型前向一行不改：`_run_batch` 传的 kwargs 与 fine_tune 完全相同，只是额外把控制条件
latent 喂给 ControlNet 分支。

## 原理

ControlNet 分支（`controlnet.py`）：

1. **冻结主模型**：`load_decoder_for_training` 加载后所有参数 `requires_grad=False`。
2. **可训练拷贝**：`controlnet_layers` —— 与冻结 `decoder.layers`（24 个 `AceStepDiTLayer`）
   结构一致的一份拷贝。
3. **零卷积门**：每个 layer 一个零初始化 `ZeroConv`（`nn.Linear`，weight/bias 全 0），
   训练初始时分支输出 = 0，主模型前向与无 ControlNet 时**完全一致**。
4. **控制条件投影**：`control_proj_in`（`Conv1d`，`patch_size` 下采样）把控制 latent
   `[B, T, 64]` 投影到 hidden 维 `[B, T//patch, 2048]`，与冻结 `proj_in` 输出对齐。
5. **注入**：对冻结 decoder 每个 DiT 层注册 forward hook，在冻结层输出后加
   `zero_conv_i(controlnet_layer_i(frozen_input + control_emb))`。

注入只发生在训练/验证前向里（分支始终 `use_cache=False` / `past_key_value=None`，不参与
自回归生成），mask / RoPE / timestep 逻辑全部复用冻结模型，零重复实现。

## 流程（两阶段）

### 1) 预处理（VAE 编码 + 歌词切片 → `cache/*.pt`）

默认控制条件复用结构音频，**可直接复用 fine_tune 已生成的缓存**，无需重复编码：

```bash
cd /home/w-4090/projects/audio_edit/script/fine_tune_controlnet_audio
# 复用已有缓存时直接跳过这步；否则：
torchrun --nproc_per_node=8 train.py --config config.yaml --preprocess
```

> 若把 `control.control_audio` 换成**其它数据**，请同时把 `training.cache` 改成新目录，
> 否则会复用缺少 `ctrl` 字段的旧缓存（旧缓存里控制条件会静默回退到结构音频）。

### 2) 训练（DDP + ControlNet）

```bash
torchrun --nproc_per_node=8 train.py --config config.yaml
# 单卡：python train.py --config config.yaml
```

长时间跑建议挂 tmux，避免 SSH 断连 SIGHUP 中断：

```bash
tmux new -s controlnet
cd /home/w-4090/projects/audio_edit/script/fine_tune_controlnet_audio
torchrun --nproc_per_node=8 train.py --config config.yaml 2>&1 | tee nohup.out
# Ctrl+b 再按 d 脱离；tmux attach -t controlnet 回来
```

**启动前计划预检**（不加载模型）：

```bash
python train.py --config config.yaml --info --nproc 8
```

### 训练/验证集划分 + 定期验证 + 指标 CSV

与 fine_tune 相同：`val_split` 划分验证集，每 `eval_every` 步评估一次（`eval_limit` 限歌数），
指标写入 `output/metrics.csv`（列 `step,train_loss,val_loss`）。各 rank 按「段数最少的 rank」
截齐每 epoch 片段数（drop-to-min）保证 DDP 同步。

## 配置

见 `config.yaml` 内注释。关键新增项：

| 键 | 默认 | 说明 |
|---|---|---|
| `control.control_audio` | `data/audio_svc` | 控制条件音频目录（可改其它数据） |
| `control.control_ext` | `.m4a` | 控制音频扩展名 |
| `control.control_layout` | `dir` | `dir` = `{id}/` 多变体；`flat` = `{id}.{ext}` |
| `control.control_dim` | `64` | VAE latent 通道数（`audio_acoustic_hidden_dim`） |
| `training.cache` | `/mnt/nvme0n1p1/audio_edit/cache` | 复用 fine_tune 缓存；换数据时改新目录 |

## 输出

主模型冻结，只保存 ControlNet 分支权重。每次保存写 `controlnet.pt`（state_dict + 元信息）
和 `meta.json`（checkpoint/variant/control_dim，用于重建分支）：

- 每 `save_every` 个 epoch：`output/epoch_N/`；
- 每 `save_every_steps` 个 optimizer step：`output/step_N/`（防中断丢进度）；
- 训练结束：`output/controlnet.pt`。

加载方式：用相同 checkpoint 加载冻结主模型，`AceStepAudioControlNet(decoder, control_dim)`
重建分支后 `load_state_dict`，再 `attach(decoder.layers)` 即可推理。

## 规模提示

与 fine_tune 相同：3945 首歌 × 平均 ~47 个歌词切片 ≈ 18.5 万条训练数据。ControlNet 分支
参数约等于 DiT 24 层的一份额外拷贝（比 LoRA 大得多，但仍远小于主模型全量），显存需求高于
LoRA 微调；建议先 `--limit` 少量 id 冒烟跑通，再放全量。
