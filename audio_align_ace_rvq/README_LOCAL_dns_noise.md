# DNS-Noise 本地副本说明

> 本文件是**下载者写的本地说明**。同目录的 `README.md` 是 HuggingFace 上游的数据集卡片，别覆盖。
> 下载日期: 2026-09-29。目的: 给音频对齐/修音流程准备噪声与 RIR 素材(具体加噪配方还没定)。

## 一句话

`humanify/DNS-Noise` 全量 90 个 parquet(17.13 GB)已完整落到本机(实际占 16 GB)，
**90/90 逐个 sha256 与 HF 的 LFS 哈希一致**，可以直接用。

- 位置: `/home/w-4090/projects/audio_edit/data/DNS-Noise`
  (软链 → `/mnt/nvme0n1p1/audio_edit/data/DNS-Noise`；下载后该盘余量 829 GB)
- 来源: <https://huggingface.co/datasets/humanify/DNS-Noise>  许可 **cc-by-4.0(可商用)**

## 内容

| 分片 | parquet | 大小 | 条数 | 采样率 | 时长 | 内容 |
|---|---|---|---|---|---|---|
| `noise/` | 48 | 16.96 GB | ~63.8k | **24 kHz** | 中位 10 s (3.6~10 s) | Freesound 噪声(打字、环境声等) |
| `rir/` | 41 | 0.17 GB | ~60.2k | **24 kHz** | 中位 1.4 s (0.1~10 s) | RWCP 房间脉冲响应 |
| `mic_ir/` | 1 | 1.2 MB | 71 | **48 kHz / 44.1 kHz** | < 0.5 s | "Collected Transients / Tiny IRs" |

每个 parquet 四个统一列:

| 列 | 类型 | 说明 |
|---|---|---|
| `audio` | `struct<bytes: binary, path: string>` | **FLAC 字节流**(不是解码后的波形) |
| `duration` | float | 秒 |
| `source_file` | string | 来源文件名(带 `#000` 之类的切片后缀) |
| `sample_rate` | int32 | 每条自带, 与表的采样率一致 |

## 用之前要注意的三件事

1. **`noise/` 和 `rir/` 是 24 kHz**, 频带只到 12 kHz；而 audio_align 用的 ACE VAE 是
   **48 kHz**。当训练输入前先想清楚这个带限怎么处理(重采样/只做低频增广/当正则)。
   `mic_ir/` 反而是 48k/44.1k, 不统一。
2. **服务器上没有任何 conda env 装了 `pyarrow`**(acestep 也没有)。要读 parquet 得先
   `pip install pyarrow`；解码 FLAC 还要 `soundfile`。本次抽检是在本地 Windows
   (`/d/tools/conda/python.exe`, pyarrow 16.1.0)上做的，不是服务器。
3. `audio` 列是**内嵌 FLAC 字节**，没有现成波形列 —— 读取要
   `pyarrow.parquet` 读 row group → 取 `audio['bytes']` → `sf.read(BytesIO(...))`。

## 校验

哈希清单在仓库里: `audio_align_ace_rvq/dns_sha256.txt`(从 HF API
`?blobs=true` 抓的 `path sha256 size`，90 行)。复核:

```bash
cd /home/w-4090/projects/audio_edit/data/DNS-Noise
awk 'NR>1{print $2"  "$1}' \
  /home/w-4090/projects/audio_edit/audio_align_ace_rvq/dns_sha256.txt > /tmp/dns.sha256
nice -n 19 ionice -c3 sha256sum -c /tmp/dns.sha256   # 期望 90 行全 OK, 无输出 FAILED
```

**只比字节数不够**(本次就踩过: 断流后的文件大小可能刚好对上)，拼装/下载完都要对 sha256。

## 怎么下的(以及为什么花了 8 小时)

服务器**直连 huggingface.co 不通**("Network is unreachable")，只能走镜像
`HF_ENDPOINT=https://hf-mirror.com`。但这个镜像:

- `hf download` 反复 `IncompleteRead` / `ReadTimeoutError` / `RemoteDisconnected`，
  降到 `--max-workers 2` 也稳不住，**这条路放弃了**；
- 单流 `curl -C -` 续传实测只有 **14~35 KB/s**，而且连接会被镜像掐断(文件停在中途)；
- 最后用 **6 条并行 Range 请求**分块下载(先 `curl -r 1000-2023` 确认返回 206)，
  聚合约 **2 MB/s**，下完**按字节偏移升序 `cat` 拼装**，再用 sha256 验收。

脚本(仓库 `audio_align_ace_rvq/`，服务器同一路径也有一份):

| 脚本 | 作用 |
|---|---|
| `fetch_dns_noise.sh` | 单流版: 按清单只补缺的，`curl -C -` 续传(慢，留作参考) |
| `fetch_dns_noise_par.sh` | 多文件并行版 `xargs -P 6` |
| `fetch_dns_tail.sh` | 把单个大文件切 6 段 Range 并行下(仅本次用) |
| `finish_dns.sh` | 剩余分段各再拆 2 条流收尾(**注意脚本内的 `exp` 检查有个已知小 bug**: 它对"前缀段"也按整段长度核对，会误报"没下全"；各分段实际已完整) |
| `assemble_dns.sh` | 按偏移拼装 + sha256 验收 + 通过才替换原文件 |
| `verify_dns.sh` | 等下载完成后校验全部 90 个文件 + 抽检 |
| `dns_sha256.txt` | `path sha256 size` 清单(91 行: 1 表头 + 90) |

下载过程日志在 `/tmp/{fetch_dns,fetch_dns_par,finish_dns}_*.log`(**/tmp 会被清，需要就早点拷走**)。
过程中已清掉 `hf download` 留下的 `.cache/huggingface/download/*.incomplete`(10.5 MB)与
`download*.log`。分段临时文件在拼装成功时已自动删除，当前目录下**没有** `.part*` 残留。

## 重跑

脚本都是幂等的: 对照清单跳过已完成文件，缺的续传。整体重下 =
`fetch_dns_noise_par.sh` → 大文件断开就用 `finish_dns.sh`/`assemble_dns.sh` → `verify_dns.sh`。
注意 `fetch_dns_tail.sh` / `finish_dns.sh` 里的偏移(`cur=129916928`)是**本次那次断点专用**的硬编码，
重下别的文件不要直接照搬。
