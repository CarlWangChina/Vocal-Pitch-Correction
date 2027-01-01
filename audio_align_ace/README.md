# audio_align_ace — 第三代模型(FSQ 码) + 挂在此目录的共享工具

目标 = ACE-Step VAE latent 的 FSQ 码(T,64)。已被第四代 RVQ 替代, 但本目录还挂着
两个跨代共享的工具:

- `test_align_common.py` — 推理测试共享工具(路径挂载/ffmpeg 解码/numpy 版 log-mel/
  开头静音检测/f0 csv/调 audio_make_* 生成失真音频)。`test_infer_rvq.py` 也 import 它。
- `vae_fsq.py` / `vae_decode.py` / `decode_latent.py` — VAE 编解码(`acestep` env,
  需要 diffusers; audio_edit env 没有所以要切)
- `dataset.py` 的 build_feature 定义了 1638 维特征顺序 [ppg, vec, f0, pd, mel]
- 评测产物: `../test_output/audio_align_ace/`(64 个 step + `ce_baseline*`)
- `output{,_8songs,_music,_song}/`: FSQ 消融实验的听感样本(fsq_L5/L9/L13/L17 层数对比)

<!-- 手写 by write_dir_readmes, 2026-10-05 05:24:30 -->
