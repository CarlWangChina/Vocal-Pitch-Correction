# 旧版最新模型部署到 p40 —— 部署说明

部署时间: 2026-10-24
目标机: `mei_p40_server` (42.81.219.227:65131, user `xiaoyu`)
模型: `audio_align_ace_rvq/ckpts_phase3/latest.pt` **step 193001**（旧语料最终模型）

## 1. 目录布局（全部在 /data/nfs，系统盘只剩 8G 不动它）

```
/data/nfs/xiaoyu/audio_edit/
├── audio_align_ace/          # 公共工具 test_align_common.py
├── audio_align_ace_rvq/      # 对齐模型 + pipeline + rvq_codebook.npy
├── script/data_preprocess/   # samoye_feats.py, preprocess_align.py, frame_rate.py …
├── samoye/                   # whisper/hubert/vits/crepe 权重（6.7G 总量的大头）
├── models/audio_align_ace_rvq/latest.pt   # step 193001
├── test_audio/               # 测试音频
├── test_output/197644_p40/   # 整首输出
├── logs/
├── p40_align.py              # CLI 推理入口（单环境版）
├── align_server.py           # HTTP 服务（纯 stdlib）
├── serve_p40.sh              # start/stop/status/logs
├── p40_selfcheck.py          # 自检
└── diag_*.py                 # 随机性诊断脚本
```

体积: 6.7 GB / 290 文件。

## 2. 环境

**复用 p40 已有的 conda env `diffpitcher`**，不新建：

- `/home/xiaoyu/anaconda3/envs/diffpitcher/bin/python` (3.10.18)
- torch 2.5.1+cu124（含 sm_60）、diffusers 0.32、librosa 0.11、transformers 5.3、numpy 2.2.6
- P40 = Pascal CC 6.1，**没有 bf16**，全程用 fp32

与 4090 的 `audio_edit` env 版本几乎完全一致，所以 float 行为对齐。

**关键差异**：4090 上主进程用 `audio_edit` env、RVQ 编码/VAE 解码 shell 到 `acestep` env；
p40 上只有一个 env，因此 `p40_align.py` 把 RVQ 编码与 VAE 解码**都在进程内做**，不 shell 出去。

## 3. 路径改写

源码里写死了 `/home/w-4090/projects/audio_edit`，用 `fix_paths_p40.sh --apply` 改成
`/data/nfs/xiaoyu/audio_edit`（11 个文件命中，真实运行时依赖 6 处：VADIR / ACE_DIR /
SAMOYE_DIR / DEFAULT_ROOT / DEFAULT_ACESTEP_PY）。改前自动备份 `.bak_p40`。

## 4. 用法

### HTTP 客户端 `p40_client.py`（2026-10-24 新增，产 `197644.p40_full_svc.wav` 同口径产物）

```bash
cd /data/nfs/xiaoyu/audio_edit
PY=/home/xiaoyu/anaconda3/envs/diffpitcher/bin/python

# p40 服务器上已有文件(推荐, 免 base64 上传)——同 197644.p40_full_svc.wav 的口径:
$PY p40_client.py --server-paths \
  --user test_audio/197644.outtune_timeshift_svc.m4a \
  --ref  test_audio/197644.orig.m4a \
  --out  test_output/197644_p40/xxx.wav

# 本地文件(base64 上传, 限 200MB 请求体):
$PY p40_client.py --user user.m4a --ref ref.m4a --out out.wav
# 从其他机器调: 加 --host <p40-ip>；截断: --max-seconds 20；不转音色: --no-svc
```

槽位语义同 CLI: `--user` → ot 槽(节奏/跑调), `--ref` → ts 槽(音准, svc=True 时先
SVC 换成 user 音色)。整首不截断时 234s 音频约 210s 返回。

### CLI

```bash
cd /data/nfs/xiaoyu/audio_edit
PY=/home/xiaoyu/anaconda3/envs/diffpitcher/bin/python

# 不带 SVC（参考音频直入 ts 槽）
CUDA_VISIBLE_DEVICES=0 $PY p40_align.py \
  --user-audio user.m4a --ref-audio ref.m4a --out-audio out.wav --no-svc

# 带 SVC（参考先换成用户音色）
CUDA_VISIBLE_DEVICES=0 $PY p40_align.py \
  --user-audio user.m4a --ref-audio ref.m4a --out-audio out.wav
```

槽位语义：`--user-audio` → ot 槽（节奏，跑调的那条）；`--ref-audio` → ts 槽（音准）。
窗口 30s / 重叠 5s / readout proj / notch 250,500，与 4090 pipeline 一致。

### HTTP 服务

```bash
bash serve_p40.sh start 18000    # 默认端口 18000（8000 被别的进程占着）
bash serve_p40.sh status
bash serve_p40.sh logs
bash serve_p40.sh stop
```

端口 18000，`GET /health`、`POST /align`。请求体：

```json
{
  "user_audio_path": "...",  "user_audio_base64": "...",  // 二选一，base64 优先
  "ref_audio_path":  "...",  "ref_audio_base64":  "...",
  "svc": true, "max_seconds": 0, "start_sec": 0
}
```

响应含 `audio_base64`（48k 立体声 wav）、`duration_s`、`T_frames`、`ckpt_step`、`elapsed_s`。

服务不常驻模型：每请求起一个子进程，按 GPU 轮转分发（8 卡），跑完即释放。

## 5. 实测结果

### 单条延迟（p40，P40 单卡）

| 场景 | 音频 | 耗时 |
|---|---|---|
| 无 SVC | 10s | 36.5s |
| 无 SVC | 20s | 37.9s |
| 带 SVC | 20s | 77.9s |
| 无 SVC | 234s（整首） | 161.6s |
| 带 SVC | 234s（整首） | 202.6s |

### 并发（4 条同时，8s 音频）

`busy_gpus=[0,1,2,3]`，总耗时 **38.9s**（串行约 144s）→ 多卡分发生效。

### 质量（`verify_197644.py`，与 4090 同口径）

| 输出 | \|Δ\|vs原（半音） | <1半音占比 | 包络 r(失真) |
|---|---|---|---|
| 4090 old_both | 0.84 | 53.8% | 0.977 |
| **p40 old_both** | **0.83** | **54.2%** | **0.977** |
| 4090 old_svc | 0.77 | 55.7% | 0.967 |
| **p40 old_svc** | **0.82** | **54.4%** | **0.955** |
| 失真输入（参照） | 1.25 | 40.3% | 1.000 |

p40 与 4090 落在同一量级，p40 的 old_both 甚至略好。

## 6. ⚠️ 必须知道的：这条管线本身不可复现

**同一条音频、同一台机器、连跑两次，输出 r=0.37（4090）/ r=0.55（p40），SNR < 0 dB。**
波形完全不同，但功能指标（音准、节奏）落在同一水平。

根因已逐段隔离（`iso_rand.py`）：

| 环节 | 两次是否一致 |
|---|---|
| **ppg** | **不一致** max\|Δ\|≈11 |
| vec | 一致 |
| **f0** | **不一致** max\|Δ\|≈5 |
| pd | 一致 |
| VAE encode / RVQ codes | 一致 |
| generate latent | 一致 |
| VAE decode | 一致 |

两个随机源：

1. **ppg** — `samoye_feats.py:100` `mel = mel + torch.randn_like(mel) * 0.1`
   注释写“samoye 原样保留”，是训练时的噪声增强。把它换成 zeros 后两次**逐位一致**。
2. **f0** — crepe `convert.py::dither()` 里 `scipy.stats.triang.rvs(...)`
   crepe 原版设计“用噪声换量化误差”，每次调用都抖动。
   （`viterbi bins` 本身一致，`bins_to_frequency` 才抖。）

**这两个随机源在 4090 上和 p40 上都存在，代码 md5 一致 —— 不是部署引入的。**

因为是训练数据的同一口径，推理时必须保留，否则和训练分布不一致。所以**没有改**。

影响：同一输入每次输出不同（可听感上的细节差异），但音准/节奏指标稳定。
如果业务上需要“同输入同输出”，需要先决定是否接受与训练口径的偏移。

## 7. 已知坑

- **`CUDA_VISIBLE_DEVICES=N` 会把该卡重编号为 cuda:0**，子进程必须用 `--gpu 0`，
  否则 `invalid device ordinal`（align_server.py 已处理）。
- 端口 8000 被别的进程（pid 3191991）占着，用 18000。
- `common.decode16` 会连带 import `preprocess_align` → `mimi_codec`，p40 没搬这个模块
  （推理不用），诊断脚本里改成直接 ffmpeg 解码。
- p40 系统盘 `/` 只剩 8G，任何新增大文件都不要写 `/`、`~/`。
- github / huggingface 完全不通；pypi 慢但通。
- 4090 → p40 已打通免密（4090 的 `~/.ssh/id_ed25519` 已加入 p40 的 authorized_keys），
  传大文件走 4090 中转比本机快得多。

## 8. 复核命令

### 启停（2026-10-24 按用户要求撤下 watchdog，恢复手动管理）

服务为测试用途：`serve_p40.sh start` 内部即 nohup 后台启动，测完用
`serve_p40.sh stop 18000` 关闭。cron 保活方案已移除（crontab 已清空）。

```bash
# 服务健康
curl -s http://127.0.0.1:18000/health | head -c 300

# 自检（import 链 + 模型加载 + 单窗推理）
cd /data/nfs/xiaoyu/audio_edit && $PY p40_selfcheck.py

# 随机性诊断（复现第 6 节）
CUDA_VISIBLE_DEVICES=0 $PY iso_rand.py
```

## auto-align 的正确实现（2026-10-25 修正）

实测这批测试对暴露了三个坑，代码已按此修正：

1. **时间映射必须是 (速率 a, 偏移 b) 两参数**，不能只估单点滞后。
   包络单点滞后在"唱速不同"时找不到稳定值。
2. **目标函数要合并包络 + f0 走向**：
   - 纯包络：停顿多/幅度平的段落退化（211606 只到 0.19）；
   - 纯 f0：有八度/倍周期歧义（211650 的 b 会被拉到 −1.6，与"ref 起步更早"矛盾）；
   - 合并后四对稳定，±2 半音内帧占比 73–83%（输入 37–48%）。
3. **规整必须在 48k 上做**，且 n_target 要按 user 时长换算，
   不能复用 16k 波形的长度（否则 48k ref 被截成 1/3）。
   顺序：warp 原始 ref（48k）→ SVC。先 SVC 后 warp 会明显变差。

参数：`POST /align` 带 `"auto_align": true` 即可；返回里的 `align` 字段给出
a / b / f0_shape_base / f0_shape_best / key_offset_semitones / warped_ref。

离线复跑脚本：`warp_all.py`（四对全流程）、`verify_final.py`（客观核验）。

## 参考音频不该做波形移调（2026-10-25）

`librosa.effects.pitch_shift` / 相位声码器类移调会把共振峰一起搬走，降 11~17 半音后
元音位置塌陷，听感是"没有舌头、听不清词"。实测可懂度（whisper 与原文汉字重合率）：

| 移调方式 | 211650 | 211734 | 频谱重心漂移 |
|---|---|---|---|
| librosa.pitch_shift | 7% | 2% | -48% / -53% |
| WORLD 只改 f0 | 25% | 80% | -6% |
| sox pitch | 61% | 83% | +5% |
| **samoye f0 缩放 + SVC** | **20~70%** | | 音色换成用户 |

**正确做法**：不要碰波形。samoye 抽 f0 → `f0 *= 2**(-semitones/12)` →
`svc_infer(model, [user], f0_shifted, ppg, vec, hp)`。
移调只作用于 f0 标量序列，共振峰由 SVC 重建，同时音色换成用户。

脚本：`make_svcref.py`（造 `__svcref.wav`）、`check_svcref.py`（可懂度核验）、
`run_final2.py`（用 svcref 跑最终输出）。
调用服务时 `svc=false`（ref 已是用户音色），`auto_align=false`（ref 已对齐）。
