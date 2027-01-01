# audio_align 数据预处理

对应 todolist 第 3 条。为音频对齐模型准备 hubert / whisper / f0 / RVQ 四路特征。

## RVQ 为什么不是 MiniMax Music 3

`MiniMaxAI/MiniMax-Music3` 发布的是**生成侧**全套:

```
condition_encoder  language_model(8B)  rvq_depth_decoder  transformer(flow matching)
vocoder  flowmatching_vae.pth  dav.pth  tokenizer(Qwen 文本)
```

里面**没有 audio → RVQ 的 encoder**:

- `rvq_depth_decoder` 是从 global LLM 的 hidden state 预测第 2~8 层码本的生成组件；
- `dav.pth` 是 Flow-VAE(548 个权重, 前缀只有 `encoder/decoder/flow/mean_proj/logs_proj/dec_in_proj`,
  没有任何 quantizer), 输出 64 维**连续** latent；
- README 也写明推理走的是 LLM hidden states, "does not require the discrete tokenizer decoder"。

所以那套 25Hz / 8 层 RVQ 只能生成、不能分析, 无法把已有波形编码成码, 对本任务不可用。

改用 **Mimi**(`kyutai/mimi`, transformers 原生 `MimiModel`, 权重在 `models/mimi`):

| | 规格 |
|---|---|
| 采样率 | 24kHz 单声道 |
| 帧率 | 12.5 Hz (hop 1920) |
| 码本 | 取前 8 层(1 语义 + 7 声学), 每层 2048 |
| 注意力 | 滑窗 250 帧(20s), 因果卷积 |

## 帧率

| 特征 | 帧率 | 来源 |
|---|---|---|
| hubert / whisper(ppg) | 50 Hz | samoye hop=320 @16kHz |
| f0 / periodicity | 100 Hz | crepe hop=320(50Hz) 再 repeat 2 |
| Mimi RVQ | 12.5 Hz | hop=1920 @24kHz |

整除比 4 和 8。**RVQ 帧数是基准, 任何情况下不重采样**(todolist: "优先保证 rvq 不发生变化");
samoye 侧特征往 RVQ 网格上贴, 见 `frame_rate.py::fit_to_codec_grid`。

## 产物

`<cache>/<dataset>/<id>.npz`, 一首歌一个文件:

| key | shape | dtype | 说明 |
|---|---|---|---|
| `codes` | (8, T) | int16 | Mimi RVQ, 12.5Hz |
| `ppg` | (T50, **1280**) | float16 | whisper encoder。large-v2 的 `n_audio_state` 是 1280, samoye 代码里注释的 "dim=1024" 是错的 |
| `vec` | (T50, 256) | float16 | hubert soft units |
| `f0` | (T100,) | float32 | Hz。注意 `compute_f0_sing` 不做清浊音门限, 所以静音处也有值, 实测非零占比 100% |
| `pd` | (T100,) | float16 | crepe periodicity, 用它判清浊音 |
| `meta` | — | json 字符串 | id / dataset / 各路帧率 / 时长 |

`ori` 只有 `codes` 和 `meta`(它在模型里只占对齐音频输出位)。

`--grid codec` 会把 ppg/vec/f0/pd 先均值池化到 12.5Hz 再存, 体积降到 1/4, 但**不可逆**,
而且 f0 是在 Hz 线性域上取均值(跨清浊音边界时这个均值没有物理意义), 只适合先跑通链路。
`--grid native`(默认)存原生帧率, 训练时再用 `fit_to_codec_grid` 贴网格,
可以随时改用 `stack` 模式无损保留 20ms/10ms 级细节。

**磁盘实测**(238s 的 `outtune/181950.npz` = 36.7 MB, `--grid native`):

```
ppg 30.5 MB   vec 6.1 MB   f0 95 KB   pd 48 KB   codes 48 KB     ≈ 37 MB/首(4 分钟)
```

ppg 一个人占 83%。需要特征的是 timeshift + outtune 两套 → 约 **74 MB/首**;
ori 只存 codes, 一首 50 KB, 可忽略。

| | `--grid native` | `--grid codec` |
|---|---|---|
| 800 首 | 59 GB | 15 GB |
| 4589 首全量 | 340 GB(放不下, 当前只剩 316 GB) | 85 GB |

## 跑法

`audio_timeshift` 要等 todolist 第 1 步生成, 所以分两趟:

```bash
# 1) 先跑 ori + outtune, 顺便把子集 id 列表定下来(写到 <cache>/ids.txt)
./run_preprocess_align.sh "ori,outtune" "1,2,3,4,5,6,7" "--limit 800"

# 2) 按 <cache>/ids.txt 生成 audio_timeshift 之后, 补跑
./run_preprocess_align.sh "timeshift" "1,2,3,4,5,6,7"
```

第 2 个参数是**卡号列表**不是卡数 —— 0 号卡上常年有别的任务占着显存, 默认排除。
`start_bg.sh` 是同样的东西甩到后台跑, 不受 ssh 断连影响(这台机器的 ssh 偶尔会重置长命令)。

### CPU 线程数(踩过的坑)

torch 默认按 `nproc` 开 OpenMP 线程。7 个进程各开满 72 条 = 504 条线程抢 72 个核,
实测 **load average 冲到 170, 吞吐 0.16 首/秒, 比单进程还慢**。
`run_preprocess_align.sh` 会按 `nproc * 7/8 / shard 数` 算好 `ALIGN_NUM_THREADS`
(72 核 7 进程 → 9)传给子进程, 这个环境变量必须在 `import torch` **之前**生效,
所以设置写在 `preprocess_align.py` 的最顶上, 不能做成命令行参数。

配合把 whisper 的 mel 挪到 GPU(`log_mel_spectrogram` 本来就是 device-aware 的,
samoye 传的是 CPU numpy 所以 STFT 落在 CPU 上), 修完 load 降到 15, 吞吐
**1.08 首/秒**, 全量 4586 首约 70 分钟。

`ids.txt` 一旦生成就会被后续所有运行复用(除非 `--rebuild-id-list`), 这样三个数据集
处理的一定是同一批歌 —— 训练要的是配对三元组。

单卡调试:

```bash
python preprocess_align.py --datasets ori,outtune --limit 4 --gpu 1 --debug
```

Mimi 编解码自检(确认帧率、分块等价性、重建听感):

```bash
python preprocess_align.py --selftest data/audio_ori/181950.mp3 \
       --selftest-out /tmp/mimi_rec.wav --gpu 1
```

## 与 samoye 的一致性

`samoye_feats.py` 逐行复刻了 samoye 的分块与噪声注入(whisper 15s/段 + mel 上 N(0,0.1) 噪声,
hubert 20s/段, f0 = `compute_f0_sing`), 保证特征分布和 `svc_inference.py` 看到的一致。
唯一的增量是额外返回 crepe 的 periodicity —— 它本来就一起算出来了, `compute_f0_sing`
里被 `return_periodicity=False` 丢掉了, 留着可以判清浊音。
