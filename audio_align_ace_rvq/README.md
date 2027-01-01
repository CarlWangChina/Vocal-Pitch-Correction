# audio_align_ace_rvq — 第四代模型(当前): ACE-Step VAE + RVQ 码(16 层 x 2048, 25Hz)

训练: `launch_train.sh`(单卡) / `launch_phase3.sh`(7 卡 torchrun)。
ckpt: `../../models/audio_align_ace_rvq/ckpts{,_phase2,_phase3}/`。

- `train.py` / `model.py` / `dataset.py` — 训练三件套(详见根 README §3-§5)
- `infer_ckpt.py` — 从 checkpoint 重跑测试集推理(空闲 GPU0)
- `pipeline_align_svc.py` — 端到端推理 pipeline: 用户音频(跑调) + 输出参考音频 ->
  samoye SVC 换音色(内容=参考, 音色=用户) -> 用户音频进 ot 槽(节奏)、B_svc 进 ts 槽(音准)
  -> 25Hz 滑窗自回归 generate(--window-sec/--overlap-sec, 重叠区交叉淡入) -> VAE 解码
- `test_infer_rvq.py` — 两用推理测试(两路给定音频 / 随机失真), 主脚本跑 audio_edit env,
  RVQ 编码/VAE 解码 shell 到 acestep env
- `rvq_encode_cli.py` — acestep env: 音频 -> VAE latent + RVQ 码
- `encode_rvq_codes.py` — 全量编码缓存 RVQ 码(7 分片并行, ACE-Step VAE)
- `rvq_codebook.npy` — RVQ 码本(16x2048, 从真实 latent 学出)
- 训练日志: `train.log` / `train_phase2.log` / `train_phase3.log` / `train_phase3b.log`
  (phase 3b: step 120001→193000 续训, 2026-09-30 启动, 5 天期)
- 评测产物: `../../test_output/audio_align_ace_rvq/<step>/`(183 个 step, 每 step 8 首
  测试 id 的 codes/f0_bins/lat npy)
- 测试/验证脚本: `seven_gpu_test.sh`、`e2e_7gpu_test.sh`、`phase3_precheck.py`、
  `verify_*.py`、`soft_decode_test.py`、`rvq_roundtrip.py`、`listen_model.py`

<!-- 手写 by write_dir_readmes, 2026-10-05 05:24:30 -->
