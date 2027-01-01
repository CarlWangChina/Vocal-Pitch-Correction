#!/usr/bin/env python3
"""单个修音任务执行器(服务子进程): 跑调人声 + 参考 -> 修音(可选门控去谈话)。

阶段(每阶段前打印 "[stage] <name>", 服务端解析进度):
  denoise UVR 预处理用户音频: 声伴分离(1_HP-UVR取人声) -> 去混响(DeEcho-DeReverb) (可选, 默认开)
  prep    特征提取 + keypoint/DTW 粗对齐   (prepare_toolcall_pair.py)
  refine  残差特征精修对齐                  (refine_map_local.py)
  gate    门控检测谈话段(可选)              (GatedAlignment, 本文件内)
  synth   samoye 重合成修音                (samoye_resynth_refined.py)
  post    门控静音(可选) -> result.wav

--tempo 1 时为节奏修正模式: 不再覆盖用户 f0, 而是把用户的 whisper/hubert
特征按 ts_map 逆映射搬到参考时间轴, f0 直接用参考音频的; 输出时长=参考时长。

用法:
  python run_pitchfix_job.py --job-dir <dir> --gate {0,1} --gpu N \
      [--denoise {0,1}] [--tempo {0,1}]
job-dir 布局(服务端准备): user/user.<ext>, ref/ref.<ext>
产物: work/(流水线中间文件), result.wav(最终输出), job.json(摘要)
"""
from __future__ import annotations

import os
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))
WEIGHT = ROOT / "weight_init"
MODELS = ROOT / "models"
PY = "/home/xiaoyu/anaconda3/envs/diffpitcher/bin/python"

STAGE_T0 = time.time()


def stage(name):
    print(f"[stage] {name}", flush=True)


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"命令失败: {' '.join(str(c) for c in cmd)}\n"
                           + r.stderr[-3000:])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--job-dir", required=True)
    p.add_argument("--gate", type=int, default=0)
    p.add_argument("--denoise", type=int, default=1)
    p.add_argument("--multispk", type=int, default=0,
                   help="多人音色(说话人识别): VAD 分段 + ECAPA 强制 3 聚类,"
                        " 同一人片段合并算一个音色向量, 逐帧注入合成")
    p.add_argument("--tempo", type=int, default=0,
                   help="节奏修正: 不再移动 f0, 而是把用户音频的 whisper/"
                        "hubert 特征按对齐逆映射搬到参考时间轴, f0 直接用"
                        "参考的; 输出时长=参考时长")
    p.add_argument("--octave", type=int, default=0,
                   help="八度对齐: softdtw 之后按 ts_map 逐帧配对双方 f0"
                        "(静音不计入), 取 L1 最小的整八度平移")
    p.add_argument("--f0-mode", default="crepe",
                   choices=("crepe", "rmvpe", "hybrid"),
                   help="f0 提取器: crepe=线上现状; rmvpe; hybrid=crepe 为主曲线, "
                        "rmvpe 判整八度, 相差>=1 个八度时把 crepe 平移过去")
    p.add_argument("--backend", default="samoye",
                   choices=("samoye", "sifigan"),
                   help="重合成后端: samoye=SVC 换音色(32k); "
                        "sifigan=WORLD 频谱包络 + SiFi-GAN 声码器(24k, 不换音色)")
    p.add_argument("--gpu", type=int, default=2)
    args = p.parse_args()
    gate_on = bool(args.gate)
    denoise_on = bool(args.denoise)
    multispk_on = bool(args.multispk)
    tempo_on = bool(args.tempo)
    octave_on = bool(args.octave)
    job = Path(args.job_dir)
    work = job / "work"
    work.mkdir(parents=True, exist_ok=True)

    u = next(iter((job / "user").glob("user.*")), None)
    rf = next(iter((job / "ref").glob("ref.*")), None)
    if u is None or rf is None:
        raise SystemExit("缺少上传音频")

    denoise_info = None
    if denoise_on:
        # ---- denoise: UVR 声伴分离 + 去混响 (只处理用户音频) ----
        stage("denoise")
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from uvr_denoise import denoise_user_audio
        try:
            u2, denoise_info = denoise_user_audio(
                u, job / "denoise", gpu_str=str(args.gpu),
                log=lambda m: print(f"[denoise] {m}", flush=True))
            u = Path(u2)
        except Exception as e:
            print(f"[denoise] 失败, 回退原始用户音频: {e}", flush=True)
            denoise_info = {"error": str(e)}

    # ---- prep: 特征 + 粗对齐 ----
    stage("prep")
    run([PY, "-u", str(WEIGHT / "prepare_toolcall_pair.py"),
         "--target", str(u), "--reference", str(rf),
         "--work-dir", str(work), "--gpu", str(args.gpu)])

    # ---- refine: 残差精修 ----
    stage("refine")
    run([PY, "-u", str(WEIGHT / "refine_map_local.py"),
         "--work-dir", str(work),
         "--ckpt", str(MODELS / "f0_align_e2e/final.pt"),
         "--gpu", str(args.gpu)])

    meta = json.loads((work / "pair_meta.json").read_text())
    stem = meta["stem"]
    tsm = np.load(work / "ts_map_refined.npy").astype(np.int64)

    # ---- gate: 谈话段检测 ----
    mask = None
    map_file = "ts_map_refined.npy"
    if gate_on:
        stage("gate")
        import torch
        sys.path.insert(0, str(WEIGHT))
        from gated_align import load_gated
        feat_tgt = np.load(work / "target_feature.npy")
        feat_ref = np.load(work / "reference_feature.npy")
        T = feat_tgt.shape[0]
        path = tsm[:T].copy()
        if T > len(tsm):
            path = np.concatenate([path, np.arange(len(tsm), T)])
        valid_map = np.zeros(T, dtype=bool)
        valid_map[:min(len(tsm), T)] = True
        model = load_gated(str(MODELS / "f0_align_e2e/final.pt"),
                           str(MODELS / "cost_gate2/best.pt"), args.gpu)
        with torch.no_grad():
            r = model(feat_tgt, feat_ref, path=path, differentiable=False)
        mask = r["mask"].cpu().numpy()
        cov = r["cov"].cpu().numpy()
        keep = mask & valid_map & cov
        tsm_g = path.copy().astype(np.int32)
        tsm_g[~keep] = -1
        np.save(work / "ts_map_gated.npy", tsm_g)
        np.save(work / "gate_mask.npy", mask)
        map_file = "ts_map_gated.npy"

    # ---- synth: samoye / sifigan 重合成 ----
    stage("synth")
    backend = args.backend
    if backend == "sifigan" and multispk_on:
        print("[synth] SiFi-GAN 后端不支持多人音色, 忽略 multispk", flush=True)
    if backend == "sifigan":
        run([PY, "-u", str(WEIGHT / "sifigan_resynth.py"),
             "--work-dir", str(work), "--map-file", map_file,
             "--tempo", "1" if tempo_on else "0",
             "--octave", "1" if octave_on else "0",
             "--f0-mode", args.f0_mode,
             "--gpu", str(args.gpu)])
        synth = work / f"{stem}_sifigan_refined.wav"
    elif multispk_on:
        # 多人音色: 说话人识别 + 合并片段向量 + 逐帧注入
        # 需要 speechbrain/sklearn, 用专用 venv(继承 diffpitcher site-packages)
        SPK_PY = "/home/xiaoyu/venvs/spk/bin/python"
        run([SPK_PY, "-u", str(WEIGHT / "samoye_resynth_multispk.py"),
             "--work-dir", str(work), "--map-file", map_file,
             "--tempo", "1" if tempo_on else "0",
             "--octave", "1" if octave_on else "0",
             "--f0-mode", args.f0_mode,
             "--gpu", str(args.gpu)])
        synth = work / f"{stem}_samoye_refined.wav"
    else:
        run([PY, "-u", str(WEIGHT / "samoye_resynth_refined.py"),
             "--work-dir", str(work), "--map-file", map_file,
             "--tempo", "1" if tempo_on else "0",
             "--octave", "1" if octave_on else "0",
             "--f0-mode", args.f0_mode,
             "--gpu", str(args.gpu)])
        synth = work / f"{stem}_samoye_refined.wav"
    if not synth.exists():
        raise RuntimeError(f"{backend} 重合成未产出")

    # ---- post: 门控静音 -> result.wav ----
    stage("post")
    if gate_on and mask is not None:
        import soundfile as sf
        wav, sr = sf.read(synth)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        k = np.hanning(25)
        k /= k.sum()
        env = np.interp(np.arange(len(wav)) / sr,
                        np.arange(len(mask)) / 25.0,
                        np.convolve(mask.astype(np.float32), k, mode="same"),
                        left=1.0, right=1.0)
        sf.write(job / "result.wav", (wav * env).astype(np.float32), sr)
    else:
        shutil.copyfile(synth, job / "result.wav")

    dur = time.time() - STAGE_T0
    summary = {"stem": stem, "gate": gate_on, "denoise": denoise_info,
               "tempo": tempo_on, "octave": octave_on,
               "f0_mode": args.f0_mode, "backend": backend,
               "seconds": round(dur, 1),
               "map": map_file}
    (job / "job.json").write_text(json.dumps(summary, indent=2))
    stage("done")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
