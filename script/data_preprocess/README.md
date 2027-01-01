# script/data_preprocess — 数据管线

- `audio_make_f0.py` — crepe f0 提取(→ `data/audio_f0/`, outtune 生成的输入)
- `audio_make_timeshift.py` — rubberband timemap 生成节奏偏移(保音高, → `data/audio_timeshift/`)
- `audio_make_outtune.py` — rubberband pitchmap 生成跑调(保节奏, → `data/audio_outtune/`)
- `audio_make_outtune_noise.py` — 跑调+加噪版(→ `data/audio_outtune_noise/`, phase 3 用;
  修复过"噪声能量为 0"的 bug)
- `audio_convert.py` — samoye SVC 批量音色转换(→ `data/audio_svc/`)
- `audio_convert.sh` / `run_full_pipeline.sh` / `run_after_transfer.sh` — 批处理壳
- `f0_test.py` / `verify_outtune_noise_snr.py` — 验证脚本
- `audio_align/` — 特征抽取与缓存(见其 README)
- 日志: `../../data/log/data_preprocess/`

<!-- 手写 by write_dir_readmes, 2026-10-05 05:24:30 -->
