# pitch_dit — ACE-Step 1.5 turbo DiT 热启动 · 连续 latent 修音模型

骨干：ACE-Step 1.5 **turbo DiT**（1.2B：d_model=2048，24 层，patch=2，双向注意力）。
目标：给定「拍平（音高抹平）的用户歌声 latent + 目标 f0」回归流匹配速度场，
输出 ACE VAE 连续 latent（64ch @25Hz，48k stereo）——即 DiffPitcher 思路的
连续 latent / DiT 版，替换旧 WORLD/mcep 24k 管线。

现役：`runs/pitchdit_b2/`（batch1 5500 首，90k 步，best 0.19717@76k）；
在训：`runs/pitchdit_b12/`（batch1+2 合并 10598 首，t_sampler=wide，90k 步）。

---

## 模型架构

### 数据流总览

```
用户歌声 48k wav ──WORLD 拍平(fastyin)──→ flat.wav ──VAE encode──→ flat_latent (B,T,64) ─┐
                                                                                          │
用户歌声 f0(fastyin, 训练) ─ f0_pack_from_f0 ─→ f0_pack (B,T,31) ────────────────────────┤
参考歌声 f0(rmvpe, 推理) ─ softdtw 对齐到用户时间轴 ─→ f0_target ─→ f0_pack ─────────────┤
chunk_mask (B,T) ────────────────────────────────────────────────────────────────────────┤
                                                                                          │
目标 latent x0 = ori_latent (B,T,64) ── xt = t·noise + (1-t)·x0 ─→ x_t (B,T,64) ─────────┤
                                                                                          ▼
        ┌──────────────────────────────  AceStepDiTModel (decoder.*)  ──────────────────────────────┐
        │                                                                                            │
        │  proj_in: Conv1d(192→2048, k=2, s=2)                                                       │
        │    输入 = cat([context_latents(128), x_t(64)])  ← 通道级联，同一段序列                      │
        │    context_latents = [flat_latent(64) ; chunk_mask 广播(64)]   ★ 干净，不加噪               │
        │    → T/2 个 token，d=2048，rotary 位置编码                                                  │
        │                                                                                            │
        │  ×24 层 [AdaLN(t) → self_attn → cross_attn(K/V=encoder) → MLP]:                            │
        │    self_attn:  双向（full / sliding 交替），主序列 = 拍平 latent + mask + 噪声 xt 的 token   │
        │    cross_attn: Q = 主序列 hidden；K/V = F0Adapter(f0_pack, flat, mask) → 2048               │
        │                                                                                            │
        │  proj_out: ConvTranspose1d(2048→64, k=2, s=2) → 预测速度场 v (B,T,64)                       │
        └────────────────────────────────────────────────────────────────────────────────────────────┘
```

### 重点 1：参考（条件）latent 加不加噪？从哪儿进 DiT？

**不加噪。** 全模型只有目标 latent `x_t` 被加噪（`xt = t·noise + (1-t)·x0`，
192 个 conv 输入通道里的 **128–191** 那 64 通道）。

条件侧（`context_latents`，通道 **0–127**）：

| 通道 | 内容 | 加噪？ |
|---|---|---|
| 0–63 | `flat_latent`：用户歌声 WORLD 拍平后过 **VAE encoder** 的 latent | **否，每个去噪步都是同一份干净 latent** |
| 64–127 | `chunk_mask` 广播成 64 通道（训练/推理同布局） | 否 |

- 它经 `proj_in` 卷积 patch 化后成为 DiT **主序列 token 的一部分**，与 `x_t`
  在同一 token 里（通道级联），随后在每层参与 **self-attention**。
- 这是 turbo 原生语义的逐通道对位复用：官方 `context_latents =
  [src_latents(64), chunk_mask 广播(64)]`，源 latent 同样不加噪——所以
  proj_in / 24 层主干权重可以**零手术**直接继承（config `in_channels=192`）。
- 训练时 `p_flat_drop=0.10`：10% 的窗把整个 context 置 null（学无条件歌声先验）。
  这是 **dropout，不是噪声**；`p_f0_null=0.05` 只丢 f0_pack。
- ACE 原生那条「参考音频 → timbre encoder → 条件序列」的路**没有使用**：
  `load_turbo_decoder` 只加载 `decoder.*`，condition encoder / tokenizer /
  detokenizer 全部不加载（权重里跳过）。修音场景里参考歌声唯一贡献的是
  它的 **f0 曲线**（见重点 2），不走任何 encoder latent。

一句话：**VAE latent 条件（拍平用户声）＝干净、不加噪、走 proj_in 卷积通道进主序列；
被加噪的只有要修的目标 latent xt。**

### 重点 2：f0 和 reference 分别接哪里？哪个 self-attention，哪个 cross-attention？

| 输入 | 接口 | 参与的注意力 | 原因 |
|---|---|---|---|
| **reference / 拍平用户歌声 latent**（含内容、音色、时间结构） | `context_latents` 通道 0–63 → `proj_in` Conv1d → 主序列 token | **self-attention**（每层，双向 full/sliding 交替） | 它就是要被「改写音高」的载体，必须逐 token 在序列内与 xt 交互 |
| **f0**（`f0_pack` 31ch @25Hz：logf0 归一、voiced、conf、一二阶差分、半音锚、16-bin 软独热(bin=2 半音, 55Hz 起)…） | `F0Adapter`: Linear(31+64+1 → 2048)+LayerNorm+位置嵌入 → turbo 自带 `condition_embedder` Linear(2048→2048) → **每层 cross-attention 的 K/V**（Q 来自主序列） | **cross-attention**（24 层每层都有） | ① f0 不进 conv 通道：原 conv 权重是在「latent+近常数 mask」上学的，塞高频 f0 会破坏热启动等价性；② SVC 成熟做法：音高条件走 cross-attn，帧级注入 |

F0Adapter 输入是 `[f0_pack(31), flat_latent(64), mask(1)]` 96 维逐帧拼接，
**25Hz 帧率与 latent token 严格对齐（无池化）**，保证 cross-attn 每帧都能
看到本帧 f0（修音的帧级精度）；同时把 flat_latent 再喂一份给 adapter，
让 cross-attn 的 K/V 自带内容上下文（f0 歧义帧可消解）。

两个源码级细节（`modeling_acestep_v15_turbo.py`，勿凭记忆改）：

- `AceStepDiTModel.forward` 内部把传入的 `attention_mask` /
  `encoder_attention_mask` **覆盖为 None**（L1392 附近）再构造 4D mask——
  即 cross-attn 实际不做掩码，f0 条件在 unvoiced 帧同样可见
  （unvoiced 由 pack 里的 voiced/conf 通道表达）；主序列双向无 padding mask。
- self-attn 是 Qwen3 风格 `is_cross_attention=False` 分支 + RMSNorm QK；
  cross-attn 分支 K/V 用独立 `k_norm/v_norm`。层结构：
  AdaLN(t→shift/scale/gate ×2) → gated self-attn 残差 → cross-attn 残差 → gated MLP。

### 张量规格速查

| 张量 | 形状 | 说明 |
|---|---|---|
| `x_t` / `ori_latent` / `flat_latent` | (B,T,64) | T=600 窗（24s），25Hz |
| `context_latents` | (B,T,128) | flat 64 + mask 广播 64 |
| proj_in 输入 | (B,T,192) | cat([ctx128, xt64]) |
| token 序列 | (B,T/2,2048) | patch=2 |
| `f0_pack` | (B,T,31) | 由 100Hz f0 4:1 池化 |
| `encoder_hidden_states` | (B,T,2048) | F0Adapter 输出 |
| VAE latent | (1,T,64) fp32 | AutoencoderOobleck 48k stereo，encode [B,2,S]→[B,64,T] |

### 流匹配约定（与 turbo 完全一致，勿改方向）

- 训练：`xt = t·noise + (1-t)·data`，目标 `v = noise - data`，MSE。
- 采样：t 从 1→0，Euler `x ← x - v·dt`；最后一步 `x0 = x - t·v`。
- 推理调度：turbo shift=3 离散 8 步表 `[1.0, 0.9545, 0.9, 0.8333, 0.75,
  0.6429, 0.5, 0.3]`；整曲按 600 帧窗 + 100 帧重叠线性交叉淡化滑窗。
- 训练 t 采样：默认 logit-normal（t=sigmoid(randn)，集中 0.2–0.8）；
  b12 起 `t_sampler=wide`（30% 均匀混合，覆盖 turbo 表 t≈1 起跳的外推区）。

### 训练范围（scope=cond）

只训 **cross_attn k/v(+k_norm/v_norm) + proj_out + F0Adapter ≈ 109.5M**；
decoder 主干 1575.5M 冻结 fp32；EMA 只存可训参数（0.999）。

---

## 目录结构

```
engine/
├── configs/            # pitchdit.yaml(基础) / pitchdit_batch1.yaml / pitchdit_b12.yaml / eval 用
├── pitchdit/
│   ├── dit_wrapper.py  # PitchDiT：turbo 加载 + F0Adapter + build_ctx + sample（权威实现，注释含接口实测）
│   ├── f0_features.py  # 100Hz f0 → 25Hz 31ch f0_pack
│   ├── dataset.py      # pair.npz 数据集 + collate + 条件 dropout
│   └── train.py        # 流匹配训练（torchrun DDP；--resume-from / --timing-test / t_sampler）
└── scripts/
    ├── resolve_input.py        # ffmpeg 归一 48k
    ├── prepare_song.py         # 单曲 CPU 制备：拍平(fastyin)+f0/conf → <sid>/{ori48k,flat48k,f0,conf}.npy/wav
    ├── prepare_batch.sh        # 批量制备（xargs 并行；list 文件缺失时 RC 仍 0，需查日志）
    ├── preencode_song.py       # 单曲 GPU 制备：VAE encode ori/flat → latent（fp16 存）
    ├── preencode_batch.sh      # 批量 preencode（5 参数，末位 shard 防余数漏编）
    ├── make_pair.py            # 打包 pair.npz（ori_latent/flat_latent/f0_pack/chunk_mask/sid）
    ├── precheck_dataset.py     # 数据预检门（voiced<0.05 判 BAD）
    ├── selfcheck.py            # 五项自检（VAE 往返/拍平/加载/前向/采样）
    ├── eval_audio.py           # 出音频验证：build_model + windowed_sample + VAE decode
    ├── eval_window.py / eval_sched.py / eval_sched2.py / eval_cross.py / eval_baselines.py
    ├── bench_sampler.py        # 采样调度对照
    ├── tune_pipeline.py        # ★ 整曲修音测试管线（denoise→softdtw 对齐→rmvpe→f0_pack→DiT→VAE→wav）
    ├── samoye_with_f0.py       # samoye so-vits 注入同一条 f0 的对照合成
    ├── run_tune11.sh / run_tune11_prepitch.sh / run_cmp11.sh   # 11 首批量
    └── summarize_tune11.py / survey_test11.py / diag4_melody.py 等诊断
```

## 数据制备（vocals_3 自监督对）

```
<data>/<sid>/{ori48k.wav, flat48k.wav, f0.npy, conf.npy, latent_ori.npy, latent_flat.npy, pair.npz}
```

- 目标 `ori_latent` = 原唱 latent；条件 `flat_latent` = 拍平重合成 latent；
  `f0_pack` 来自与 flat 同源的 fastyin 曲线（推理侧 rmvpe 是已知前端差异）。
- batch1 = 桶 17–28（5500 clean），batch2 = 桶 29–40（5098 clean / 5130-32 BAD）；
  `pitch_dit_data/batch12/` 为两者的**绝对路径软链**合集（10598；注意 `find`
  不跟软链，判数用 `ls -d $DATA/*/conf.npy`）。

## 训练与看门狗

```bash
# 手动起训（7 卡避 0 号；必须 screen，nohup 会被杀）
cd engine && screen -dmS pitchdit bash -c 'CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 \
  <PY> -m torch.distributed.run --nproc_per_node=7 -m pitchdit.train --config configs/pitchdit_b12.yaml'
```

- 看门狗 `../watchdog.sh`（screen `pitchdit_wd`，状态文件 `../.watchdog_state`）：
  训练掉线 → 从 latest.pt resume；制备/preencode 缺 → 拉起。内部
  `ulimit -n 65536`（7 rank × 8 worker 的 NFS fd 会打爆 1024 软限，
  12-15 13:43 事故）；`train.py` val DataLoader 固定 num_workers=0 +
  `set_sharing_strategy("file_system")` 防 fd 泄露。
- 数据齐线判活：`NC=$(ls -d "$DATA"/*/conf.npy | wc -l)`。

## 整曲修音测试（11 首对照）

`engine/scripts/tune_pipeline.py`：denoise(UVR) → softdtw 对齐
（`prepare_toolcall_pair.py`+`refine_map_local.py` → `ts_map_refined`）→
rmvpe 双侧 f0 → 映射+整八度自适应 → f0_pack → DiT 采样 → VAE decode → 48k。

同一条 f0（softdtw+rmvpe+octave adapt）下三后端对照（b2 best）：

| 后端 | vs f0_target 中位 |
|---|---|
| 用户原声 | 275 c |
| dit（median 拍平条件） | 233 c |
| dit（prepitch：WORLD 先按目标 f0 重合成，dit 只精修） | 48 c |
| samoye so-vits（注入同一条 f0） | **7.6 c** |

结论：对齐/f0 无罪；b2 的 DiT 从拍平条件逐帧重建旋律能力不足（数据/步数/t 分布），
`prepitch` 绕道可用。b12（10598 首 + wide t）训完后重跑对照。

## 环境注意（p40）

- 全程 fp32（CC 6.1 无 bf16，`load_turbo_decoder` 内 `dit.float()`）。
- env：`~/anaconda3/envs/diffpitcher`（torch 2.5.1+cu124 含 sm_60）。
- turbo 权重 `../models/turbo/`（4.45G，md5 53d02d82…）；VAE
  `/data/nfs/xiaoyu/audio_edit/models/ace-step/vae`。
- 0 号卡用户 samoye 进程勿动；训练用 CVD=1..7，推理/测试临时用 CVD=0。
- 部署与依赖细节见 `setup_p40.md`。
