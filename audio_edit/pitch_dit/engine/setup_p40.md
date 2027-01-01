# p40 部署与依赖说明（pitch_dit）

## p40 上的最终布局

```
/data/nfs/xiaoyu/audio_edit/pitch_dit/
├── engine/                    # 本工程（configs/ pitchdit/ scripts/ README.md）
├── models/turbo/              # config.json + model.safetensors(4.45G) + configuration_acestep_v15.py
│                              #   + modeling_acestep_v15_turbo.py(从 acestep_src 拷) + silence_latent.pt
└── acestep_src/               # ACE-Step-1.5 官方源码（只读参考 + modeling import 路径）
```

VAE（已在役）: `/data/nfs/xiaoyu/audio_edit/models/ace-step/vae`（AutoencoderOobleck 48k）。

## 依赖关键事实（2026-11-16 核查）

- p40 现役 env `diffpitcher`: torch 2.5.1+cu124（含 sm_60）、diffusers 0.32.1、
  transformers 5.3.0、pyworld/librosa/soundfile 齐全。
- turbo modeling 需要的 transformers API: `GradientCheckpointingLayer`
  (transformers>=4.41)、`transformers.models.qwen3.modeling_qwen3`（Qwen3RMSNorm 等,
  transformers>=4.51）、`vector_quantize_pytorch`（仅 tokenizer 用，DiT 本体不需要）。
  **diffpitcher 的 transformers 5.3.0 满足上述要求，无需升级。**
- DiT 权重是 bf16 存储的 safetensors；P40(CC 6.1) 无 bf16 计算单元，
  `load_turbo_decoder` 已做 `dit.float()` 全量转 fp32 —— 首次加载约 5GB 内存峰值。
- 8×P40 全部空闲（2026-11-16 实测 0-7 卡 ≤2MiB）。

## 传输方式（p40 不通 hf/github）

本地已下载完毕（`/opt/data/pitchdit_dl/`）:
- `turbo_model.safetensors` 4,787,825,604 B, md5 53d02d82081967e1c25da068e7981b00
- `turbo_config.json` / `turbo_configuration.py` / `silence_latent.pt`
- `acestep_src/`（github codeload 主分支 tarball）
- `engine/`（本工程全部代码）

→ 统一 `scp`/`rsync` 到 p40（内网直传，p40 系统盘仅 20G 余，全放 /data/nfs）。

## 为什么用 turbo 而不是 xl-base

- xl-base 4B / 19G: P40 24G fp32 训练放不下（权重+梯度+Adam≈64G），offload 训练
  一轮按周计。
- turbo 1.2B: fp32 权重 4.8G + 梯度 4.8G + AdamW 状态 9.6G ≈ 19.2G，24G 卡放得下
  （batch 靠 grad-accum 补）；CFG 已蒸馏，无 CFG 双前向，训练步时省一半。
- flow matching 目标/时间表与 turbo 推理管线完全一致（shift=3 离散 8 步表）。

## 风险与回退（2026-11-16 selfcheck 后更新）

- ~~transformers API 冲突~~ 已排除：turbo DiT 在 transformers 5.3.0 下加载/前向/采样全通。
- fp32 full AdamW 在 24G 上 OOM（1.575B×16B/参数 = 25.2G > 24G）→ **训练范围定为
  `cond`**: 冻结 trunk，只训 cross-attn k/v(+k/q_norm) + proj_out + F0Adapter，
  可训参数 **109.5M**（实测）。`scope: full` 仅 48G+ 卡可用。
- f0 提取器: dio 在 48k 直抽不可靠（拍平后 std 6.2Hz），**统一用 librosa.pyin**
  （16k 重采样, 拍平后 std 1.7–2.0Hz, voiced 92%）。pyin 10s 约 3.5s CPU——
  数据制备 21k 首约 21×240s×0.35 ≈ 5 CPU·h，可 8 进程并行。
- **拍平包络判据必须用 WORLD log 谱包络余弦（实测 0.9933），不能用 mel 余弦**——
  拍平把谐波搬位置，mel 余弦只有 0.73，与包络无关。
- selfcheck/数据制备一律**先全曲选最响窗再处理**：197644 前 50s 近静音(-62dB)，
  直接截前 10s 会让 voiced 比例假性跌到 2%。

## 实测性能（P40 fp32, bench_step 2026-11-16）

| 配置 | 耗时/步 | 峰值显存 | 8 卡吞吐 |
|---|---|---|---|
| cond, B=1, T=600 | 662 ms | 8.7 GiB | 12.1 step/s (eff_batch 8) |
| cond, B=2, T=600 | 1006 ms | 10.2 GiB | 7.95 step/s (eff_batch 16) |
| full AdamW | — | OOM (>23.9G) | — |

48h 预算（8 卡, B=2×grad_accum4 → eff_batch 64/更新）:
- 更新数 = 48×3600×8/1006/4 ≈ **34 万 updates**；按 60k steps 计一轮 ≈ 8.4h，
  **48h 可跑 4–5 轮**（或 1 轮 60k steps + 大量评测/重训余量）。
- 数据制备（21k 首 latent 预编码 + 拍平）预计 1–2 天 GPU 空闲时段完成（另计）。

## 数据/盘预算（复核于 2026-11-16）

- 训练 npz（2 路 latent fp32 + f0_pack + mask）: 21 447 首 × 240s 均长 ≈ **66 GB**
- f0/conf npy（100Hz fp32）: ≈ **4 GB**
- /data/nfs 余 20 TB —— 预算无压力。
- turbo 权重 + engine + acestep_src ≈ 5 GB。

## 下一步（开工时，本次只搭建不执行）

1. ~~selfcheck~~ **已通过（2026-11-16, ALL_PASS, DONE_RC=0）**: A mel_cos 0.9904 /
   B pyin 拍平 std 2.03Hz + WORLD 包络 cos 0.9933 / C 1575.5M fp32 全继承 /
   D f0 敏感度 0.686 / E 8 步采样有限。
2. 用 audio_ori 抽 50 首 pilot 走 make_flat_mel → preencode → make_pairs → precheck；
3. pilot 听 flat 重合成的音质（拍平伪影水平）再定全量；
4. `bash engine/scripts/run_train.sh`（内含预检门 + 单卡 timing-test + 8 卡 DDP）。
