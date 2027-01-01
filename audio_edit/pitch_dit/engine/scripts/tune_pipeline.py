#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""pitch_dit 修音测试 pipeline（11 首整曲）。

链路:
  1) denoise   UVR 人声分离 + 去混响（复用 pitchfix_service/uvr_denoise.py）
  2) align     prepare_toolcall_pair.py (keypoint+hard-DTW) + refine_map_local.py (SoftDTW 残差精修)
               → ts_map_refined.npy（25Hz: 用户帧 t ↔ 参考帧 j）
  3) f0        rmvpe 抽 用户/参考 两条 100Hz f0 → 用 ts_map_refined 把参考 f0 映射到用户时间轴
               = 修音目标旋律 f0_target（送进模型的条件）
  4) flatten   WORLD 用 rmvpe 的 用户 f0 拍平用户音频 → flat48k（模型内容条件）
  5) infer     VAE encode(flat) → flat_latent; f0_pack(f0_target) → PitchDiT.sample(600帧窗滑窗)
               → VAE decode → notch(250,500) → 48k wav
  6) metrics   输出 wav 的 rmvpe f0 vs f0_target（中位 cents / 八度错率 / 覆盖率），并可与 samoye 基线对比

用法:
  python tune_pipeline.py --src user.m4a --ref ref.m4a --out-dir OUT --name SONG \
      [--align-from EXISTING_WORK_DIR] [--gpu 0] [--denoise 1]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

SR = 48000
LAT_HZ = 25
F0_HZ = 100
WIN = 600          # 24s, 与训练窗口一致
OVL = 100

ROOT = Path("/data/code/PythonProjects/pitchfix")
WEIGHT = ROOT / "weight_init"
ENGINE = Path("/data/nfs/xiaoyu/audio_edit/pitch_dit/engine")
PY = "/home/xiaoyu/anaconda3/envs/diffpitcher/bin/python"

sys.path.insert(0, str(WEIGHT))
sys.path.insert(0, str(ENGINE / "scripts"))
sys.path.insert(0, str(ENGINE))
sys.path.insert(0, "/data/nfs/xiaoyu/audio_edit/audio_align_ace")
sys.path.insert(0, str(ROOT / "pitchfix_service"))
sys.path.insert(0, str(ROOT))


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd, env=None):
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"命令失败: {' '.join(map(str, cmd))}\n{r.stderr[-3000:]}")
    return r


# --------------------------------------------------------------------------- #
# stages
# --------------------------------------------------------------------------- #
def stage_align(user_wav, ref_wav, work, gpu):
    """keypoint + hard-DTW → ts_map.npy, 再 SoftDTW 残差精修 → ts_map_refined.npy"""
    env = dict(os.environ, PITCHFIX_ROOT=str(ROOT))
    run([PY, "-u", str(WEIGHT / "prepare_toolcall_pair.py"),
         "--target", str(user_wav), "--reference", str(ref_wav),
         "--work-dir", str(work), "--gpu", str(gpu)], env=env)
    run([PY, "-u", str(WEIGHT / "refine_map_local.py"),
         "--work-dir", str(work),
         "--ckpt", str(ROOT / "models/f0_align_e2e/final.pt"),
         "--gpu", str(gpu)], env=env)


def rmvpe_100(wav_path, device="cuda:0"):
    """rmvpe f0 @100Hz (Hz, 0=unvoiced)。"""
    import hybrid_f0 as hy
    y16 = hy._to_16k(str(wav_path))
    return hy.rmvpe_f0(y16, device=str(device)).astype(np.float32)


def map_ref_f0_to_user(f0_ref, amap25, n_user100, voiced_user=None):
    """ts_map_refined(25Hz: t→j) 把参考 f0(100Hz) 映射到用户 100Hz 时间轴。

    与 samoye_resynth_refined.py 的 default 模式同一口径:
      i(100Hz) → t=i//4 → j = amap[t]*4 + i%4
    用户完全没覆盖/映射到 -1 的帧 → 0 (unvoiced)。
    """
    n = int(n_user100)
    out = np.zeros(n, dtype=np.float32)
    if len(amap25) == 0 or len(f0_ref) == 0:
        return out
    i = np.arange(n)
    t = np.clip(i // 4, 0, len(amap25) - 1)
    j = np.clip(amap25[t].astype(np.int64) * 4 + (i % 4), 0, len(f0_ref) - 1)
    vals = f0_ref[j]
    covered = (i // 4 < len(amap25)) & (amap25[t] >= 0)
    out[covered] = vals[covered]
    if voiced_user is not None:
        # 用户静音帧不给目标音高（模型条件里也应是 unvoiced）
        out[(voiced_user <= 0)] = 0.0
    return out


def octave_adapt_k(f0_user_100, f0_target_100, max_k=2):
    """按对齐后的 25Hz 配对帧（4 帧中位）求 L1 最优整八度平移 k。

    口径同 pitchfix octave_align.octave_shift_l1：双方 voiced 才计入，
    目标应乘 2^-k 到用户音域。返回 (k, stats)。
    """
    def pool25(x):
        n = (len(x) // 4) * 4
        if n == 0:
            return np.zeros(0, np.float32)
        return np.median(x[:n].reshape(-1, 4), axis=1)

    u25, t25 = pool25(f0_user_100), pool25(f0_target_100)
    n = min(len(u25), len(t25))
    m = (u25[:n] > 0) & (t25[:n] > 0)
    stats = {"paired_25hz": int(m.sum())}
    if m.sum() < 20:
        stats["note"] = "too few paired frames, keep k=0"
        return 0, stats
    lu = np.log2(u25[:n][m]); lt = np.log2(t25[:n][m])
    ks = list(range(-max_k, max_k + 1))
    l1 = [float(np.mean(np.abs(lu - lt + k))) for k in ks]
    best = int(ks[int(np.argmin(l1))])
    stats.update({"k": best,
                  "l1_st_before": round(l1[ks.index(0)] * 12, 2),
                  "l1_st_after": round(min(l1) * 12, 2),
                  "l1_by_k_st": {str(k): round(v * 12, 2) for k, v in zip(ks, l1)}})
    return best, stats


def world_resynth_at(wav48, f0_synth_100, f0_analysis_100):
    """WORLD: 用 f0_analysis 分析 sp/ap(保持用户包络)，以 f0_synth 曲线合成。"""
    import pyworld as pw
    x64 = np.asarray(wav48, dtype=np.float64)
    hop = SR // 100
    _t, t = pw.dio(x64, SR, frame_period=hop / SR * 1000)
    n = min(len(t), len(f0_analysis_100))
    f0a = np.zeros(len(t), dtype=np.float64)
    f0a[:n] = f0_analysis_100[:n]
    sp = pw.cheaptrick(x64, f0a, t, SR)
    ap = pw.d4c(x64, f0a, t, SR)
    f0s = np.zeros(len(t), dtype=np.float64)
    m = min(len(t), len(f0_synth_100))
    f0s[:m] = f0_synth_100[:m]
    y = pw.synthesize(f0s, sp, ap, SR, frame_period=hop / SR * 1000)
    return y.astype(np.float32)[: len(wav48)]


def flatten_with_f0(wav48, f0_100, med=None):
    """WORLD 拍平。med=None 用 f0_100 的中位；给了 med 则用该常数合成。

    训练对 (ori, flat) 里 flat 的常数音高 = ori 的中位，与目标旋律同一音域；
    推理时把拍平音域设在 target_f0 中位附近可避免"音域错配"（诊断 G_f 变体）。
    """
    from make_flat_mel import flatten
    if med is None:
        flat, med = flatten(wav48, SR, f0_100)
        return flat, med
    import pyworld as pw
    x64 = np.asarray(wav48, dtype=np.float64)
    hop = SR // 100
    _t, t = pw.dio(x64, SR, frame_period=hop / SR * 1000)
    n = min(len(t), len(f0_100))
    f0_w = np.zeros(len(t), dtype=np.float64)
    f0_w[:n] = f0_100[:n]
    sp = pw.cheaptrick(x64, f0_w, t, SR)
    ap = pw.d4c(x64, f0_w, t, SR)
    f0_flat = np.where(f0_w > 0, float(med), 0.0)
    flat = pw.synthesize(f0_flat, sp, ap, SR, frame_period=hop / SR * 1000)
    return flat.astype(np.float32)[: len(wav48)], float(med)


def build_f0_pack(f0_target_100, mask_100):
    from pitchdit.f0_features import f0_pack_from_f0
    f0 = np.asarray(f0_target_100, dtype=np.float32)
    conf = np.asarray(mask_100, dtype=np.float32)
    pack25 = f0_pack_from_f0(f0, conf)                    # (T25,31)
    m = conf.copy()
    if len(m) % 4:
        m = np.concatenate([m, np.zeros(4 - len(m) % 4, np.float32)])
    mask25 = m.reshape(-1, 4).mean(axis=1).astype(np.float32)
    return pack25, mask25


def sample_windows(model, flat, pack, mask, dev, steps=8, seed=0):
    """与 eval_audio.windowed_sample 同逻辑: 600 帧窗 + 100 帧 overlap, 线性交叉淡入淡出。"""
    import torch
    T = flat.shape[0]
    f = torch.from_numpy(flat.astype(np.float32)).to(dev)
    p = torch.from_numpy(pack.astype(np.float32)).to(dev)
    m = torch.from_numpy(mask.astype(np.float32)).to(dev)
    if T <= WIN:
        return model.sample(f[None], p[None], m[None], steps=steps, seed=seed)[0].float().cpu().numpy()
    hop = WIN - OVL
    acc = np.zeros((T, 64), dtype=np.float64)
    wsum = np.zeros((T, 1), dtype=np.float64)
    edge = np.linspace(0.05, 1.0, OVL)
    pos = 0
    while pos < T:
        s = min(pos, T - WIN)
        e = s + WIN
        o = model.sample(f[None, s:e], p[None, s:e], m[None, s:e],
                         steps=steps, seed=seed)[0].float().cpu().numpy()
        w = np.ones(WIN)
        if s > 0:
            w[:OVL] = edge
        if e < T:
            w[-OVL:] = edge[::-1]
        acc[s:e] += o.astype(np.float64) * w[:, None]
        wsum[s:e] += w[:, None]
        if e >= T:
            break
        pos += hop
    return (acc / np.maximum(wsum, 1e-8)).astype(np.float32)


def f0_stats(f0_pred, f0_ref, name="pred"):
    """voiced 帧 f0 对比: 中位/均值绝对 cents 误差, 八度错率, 覆盖率。"""
    n = min(len(f0_pred), len(f0_ref))
    a, b = f0_pred[:n], f0_ref[:n]
    both = (a > 0) & (b > 0)
    res = {"frames": int(n), "voiced_pred": int((a > 0).sum()),
           "voiced_ref": int((b > 0).sum()),
           "voiced_ratio_pred": round(float((a > 0).mean()), 4),
           "voiced_ratio_ref": round(float((b > 0).mean()), 4)}
    if both.sum() > 10:
        c = 1200.0 * np.log2(a[both] / b[both])
        res["cents_abs_median"] = round(float(np.median(np.abs(c))), 2)
        res["cents_abs_mean"] = round(float(np.mean(np.abs(c))), 2)
        res["cents_abs_p90"] = round(float(np.percentile(np.abs(c), 90)), 2)
        res["octave_err_frac"] = round(float((np.abs(np.abs(c) - 1200.0) < 100.0).mean()), 4)
        res["signed_median_st"] = round(float(np.median(c) / 100.0), 3)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="用户跑调人声 (m4a/wav)")
    ap.add_argument("--ref", required=True, help="参考原唱")
    ap.add_argument("--name", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--align-from", default=None,
                    help="已有对齐结果目录（含 ts_map_refined.npy/target_input.wav/reference_input.wav）")
    ap.add_argument("--ckpt", default=str(ENGINE / "runs/pitchdit_b2/best.pt"))
    ap.add_argument("--config", default=str(ENGINE / "configs/pitchdit_b1_eval.yaml"))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--denoise", type=int, default=1)
    ap.add_argument("--baseline", default=None, help="对比: 已有 samoye 输出 wav")
    ap.add_argument("--flat-mode", default="prepitch", choices=("median", "prepitch"),
                    help="模型的内容条件 flat 怎么来: median=常数拍平(训练同源, 音域=target 中位); "
                         "prepitch=WORLD 直接按 f0_target 曲线重合成(旋律已在 target, 模型做音质精修)")
    ap.add_argument("--octave-adapt", type=int, default=1,
                    help="对齐后把参考 f0 整八度平移到用户音域 L1 最优 (默认开)\n"
                         "—— 训练对里 target 与 flat 总在同一音域，模型没学过跨八度")
    args = ap.parse_args()

    import soundfile as sf
    import torch

    name = args.name or Path(args.src).stem
    outd = Path(args.out_dir) / name
    work = outd / "work"
    work.mkdir(parents=True, exist_ok=True)
    os.environ["PITCHFIX_ROOT"] = str(ROOT)
    t_all = time.time()
    timing = {}

    # ---- 1. denoise -------------------------------------------------------
    t0 = time.time()
    if args.denoise:
        from uvr_denoise import denoise_user_audio
        u2, denoise_info = denoise_user_audio(args.src, outd / "denoise",
                                              gpu_str=str(args.gpu),
                                              log=lambda m: log(f"[denoise] {m}"))
        user_wav = Path(u2)
    else:
        user_wav = Path(args.src)
        denoise_info = None
    timing["denoise"] = round(time.time() - t0, 1)
    log(f"denoise {timing['denoise']}s -> {user_wav}")

    # ---- 2. align (softdtw) ----------------------------------------------
    t0 = time.time()
    if args.align_from:
        src = Path(args.align_from)
        for fn in ("ts_map_refined.npy", "ts_map.npy", "target_input.wav",
                   "reference_input.wav", "pair_meta.json", "reference_feature.npy"):
            if (src / fn).exists() and not (work / fn).exists():
                os.symlink(src / fn, work / fn)
        log(f"align reused from {src}")
    else:
        stage_align(user_wav, Path(args.ref), work, args.gpu)
    timing["align"] = round(time.time() - t0, 1)
    log(f"align {timing['align']}s")

    target_wav = work / "target_input.wav"
    ref_wav = work / "reference_input.wav"
    amap = np.load(work / "ts_map_refined.npy").astype(np.int64)

    # ---- 3. f0: rmvpe(用户/参考, 目标旋律) + fastyin(训练同源, 用于 flat 拍平) ----
    t0 = time.time()
    dev = f"cuda:{args.gpu}"
    torch.cuda.set_device(args.gpu)
    f0_user = rmvpe_100(target_wav, dev)
    f0_ref = rmvpe_100(ref_wav, dev)
    wav_u, sr_u = sf.read(str(target_wav), dtype="float32", always_2d=True)
    wav_u = wav_u.mean(axis=1)
    assert sr_u == SR
    n_user100 = len(wav_u) * F0_HZ // SR
    f0_user = f0_user[:n_user100]
    if len(f0_user) < n_user100:
        f0_user = np.concatenate([f0_user, np.zeros(n_user100 - len(f0_user), np.float32)])
    f0_target = map_ref_f0_to_user(f0_ref, amap, n_user100, voiced_user=(f0_user > 0))
    # flat 拍平用的 f0：训练同源 fastyin（模型见到的 flat_latent 就是这么来的）
    from make_flat_mel import extract_f0_conf as _fy
    f0_flat_src, _ = _fy(wav_u, SR)
    f0_flat_src = np.asarray(f0_flat_src[:n_user100], dtype=np.float32)
    if len(f0_flat_src) < n_user100:
        f0_flat_src = np.concatenate([f0_flat_src, np.zeros(n_user100 - len(f0_flat_src), np.float32)])
    oct_k, oct_stats = 0, None
    if args.octave_adapt:
        oct_k, oct_stats = octave_adapt_k(f0_user, f0_target)
        if oct_k != 0:
            f0_target = f0_target * (2.0 ** (-oct_k))
            f0_target[(f0_user <= 0)] = 0.0
    timing["f0_rmvpe"] = round(time.time() - t0, 1)
    np.save(outd / "f0_user_rmvpe.npy", f0_user)
    np.save(outd / "f0_ref_rmvpe.npy", f0_ref)
    np.save(outd / "f0_target.npy", f0_target)
    if oct_stats is not None:
        (outd / "octave_adapt.json").write_text(json.dumps(oct_stats, indent=1))
    log(f"rmvpe f0 {timing['f0_rmvpe']}s  user_voiced={float((f0_user>0).mean()):.2f} "
        f"target_voiced={float((f0_target>0).mean()):.2f}")

    # ---- 4. WORLD flatten (fastyin 分析; 音域 = target 中位, 诊断 G_f) -----
    t0 = time.time()
    med_tgt = float(np.median(f0_target[f0_target > 0])) if (f0_target > 0).any() else None
    if args.flat_mode == "prepitch":
        flat = world_resynth_at(wav_u, f0_target, f0_flat_src)
        med = med_tgt
    else:
        flat, med = flatten_with_f0(wav_u, f0_flat_src, med=med_tgt)
    sf.write(outd / "flat48k.wav", flat, SR, subtype="FLOAT")
    timing["flatten"] = round(time.time() - t0, 1)
    log(f"flatten {timing['flatten']}s med_f0={med:.1f}")

    # ---- 5. pitch_dit inference -------------------------------------------
    t0 = time.time()
    import vae_fsq
    from preencode_song import encode_long
    from eval_audio import build_model, load_cfg

    cfg = load_cfg(args.config)
    vae_fsq.VADIR = cfg["model"]["vae_dir"]
    vae = vae_fsq.load_vae(device=dev, dtype="float32")
    with torch.no_grad():
        flat_lat = encode_long(vae, vae_fsq, flat)
    del vae
    torch.cuda.empty_cache()

    pack25, mask25 = build_f0_pack(f0_target, (f0_target > 0).astype(np.float32))
    T25 = min(len(flat_lat), len(pack25), len(mask25))
    flat_lat, pack25, mask25 = flat_lat[:T25], pack25[:T25], mask25[:T25]

    model, _ = build_model(args.config, args.ckpt, dev)
    fixed = sample_windows(model, flat_lat, pack25, mask25, dev,
                           steps=args.steps, seed=0)
    del model
    torch.cuda.empty_cache()

    vae = vae_fsq.load_vae(device=dev, dtype="float32")
    with torch.no_grad():
        w = vae_fsq.decode_chunked(torch.from_numpy(fixed), vae)
        w = vae_fsq.notch_filter(w, freqs=(250.0, 500.0))
    wav_out = w.numpy().T.astype(np.float32)  # [S,2]
    sf.write(outd / "result.wav", wav_out, SR, subtype="FLOAT")
    timing["infer"] = round(time.time() - t0, 1)
    log(f"infer {timing['infer']}s  out={len(wav_out)/SR:.1f}s T25={T25}")

    # ---- 6. metrics -------------------------------------------------------
    t0 = time.time()
    f0_out = rmvpe_100(outd / "result.wav", dev)
    n = min(len(f0_out), len(f0_target))
    res = {"name": name, "dur_out_s": round(len(wav_out) / SR, 2),
           "dur_in_s": round(len(wav_u) / SR, 2), "T25": int(T25),
           "target_voiced": round(float((f0_target > 0).mean()), 4),
           "user_voiced": round(float((f0_user > 0).mean()), 4),
           "out_vs_target": f0_stats(f0_out[:n], f0_target),
           "out_vs_user": f0_stats(f0_out[:n], f0_user),
           "octave_adapt": {"k": int(oct_k), "stats": oct_stats},
           "flat_mode": args.flat_mode}
    if args.baseline and Path(args.baseline).exists():
        f0_b = rmvpe_100(args.baseline, dev)
        res["samoye_baseline_vs_target"] = f0_stats(f0_b[:n], f0_target)
        res["baseline"] = str(args.baseline)
    timing["metrics"] = round(time.time() - t0, 1)
    res["timing"] = timing
    res["total_s"] = round(time.time() - t_all, 1)
    (outd / "metrics.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    log(f"done {res['total_s']}s  out_vs_target={res['out_vs_target'].get('cents_abs_median')}c "
        f"oct={res['out_vs_target'].get('octave_err_frac')}")
    print(json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
