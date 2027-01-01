#!/usr/bin/env python3
"""Pure samoye re-synthesis of one test_2 pair.

两种模式(``--tempo``):
  默认(0): 输出时间轴 = 用户时间轴。内容(ppg/vec)与音色来自用户音频,
          f0 由参考 f0 经 ts_map 顺映射覆盖(25Hz -> 100Hz)。
  tempo(1): 节奏修正。输出时间轴 = 参考时间轴。f0 直接用参考音频的 f0;
          被搬动的是**用户的 whisper/hubert 帧特征**, 按 ts_map 的逆映射
          内插到参考时间轴上(等同把用户唱的时间格改写为参考的时间格),
          音色仍取用户。输出时长 = 参考时长。

Synthesis = samoye so-vits SVC (32 kHz output).
"""
from __future__ import annotations

import os
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))
WEIGHT = ROOT / "weight_init"
sys.path.insert(0, str(ROOT / "script/data_preprocess"))
sys.path.insert(0, str(WEIGHT))
import audio_convert as ac  # noqa: E402
from tempo_warp import build_inverse_map, warp_features  # noqa: E402
from octave_align import octave_shift_l1, scale_f0  # noqa: E402


def hybrid_f0_track(wav_path, device):
    """crepe 为主曲线, rmvpe 判八度: rmvpe 与 crepe 相差 >=1 个八度时,
    把 crepe 整八度平移过去; 微曲线仍完全来自 crepe。

    与 hybrid_f0.arbitrate 的区别: 这里逐帧直接判, 不做窗口共识/平滑/补洞,
    即用户口径的"先 crepe, 再 rmvpe, 以 crepe 为准, 超一个八度就平移"。
    """
    import hybrid_f0 as hy
    y16 = hy._to_16k(wav_path)
    f_crepe, _per = hy.crepe_f0(y16, device=str(device))
    f_rmvpe = hy.rmvpe_f0(y16, device=str(device))
    n = min(len(f_crepe), len(f_rmvpe))
    out = f_crepe.copy()
    a, b = f_crepe[:n], f_rmvpe[:n]
    m = (a > 0) & (b > 0)
    k_short = np.zeros(n, dtype=np.int8)
    if m.any():
        d = 12.0 * np.log2(a[m] / b[m])          # 半音
        kk = np.rint(d / 12.0)
        # 接近整八度(残差 <=3st)且确实动了至少一个八度
        ok = (np.abs(d - 12.0 * kk) <= 3.0) & (np.abs(kk) >= 1)
        k_short[m] = np.where(ok, kk, 0).astype(np.int8)
    # 两个提取器的帧数可能差 1~2 帧(总长不同), k 补到 out 长度
    k = np.zeros(len(out), dtype=np.int8)
    k[:n] = k_short
    nz = (k != 0) & (out > 0)
    out[nz] = out[nz] * np.power(2.0, -k[nz].astype(np.float32))
    stats = {"mode": "hybrid", "frames": int(len(out)),
             "shifted_frames": int(nz.sum()),
             "shifted_ratio": round(float(nz.sum() / max(int((out > 0).sum()), 1)), 4),
             "k_hist": {str(i): int((k == i).sum()) for i in (-2, -1, 0, 1, 2)
                        if (k == i).any()}}
    return out.astype(np.float32), stats


def extract_f0_by_mode(wav_path, mode, device):
    """按 --f0-mode 取 f0 (100Hz)。hybrid 额外返回统计。

    三种模式都做 int() 取整, 与线上 ac.extract_pitch 的口径一致
    (复刻 save_csv_pitch/load_csv_pitch 的往返), 保证只有提取器这一个变量。
    """
    def _int(x):
        return np.asarray([int(v) for v in x], dtype=np.float32)

    if mode == "crepe":
        return np.asarray(ac.extract_pitch(str(wav_path)), dtype=np.float32), None
    if mode == "rmvpe":
        import hybrid_f0 as hy
        y16 = hy._to_16k(wav_path)
        return _int(hy.rmvpe_f0(y16, device=str(device))), {"mode": "rmvpe"}
    f, st = hybrid_f0_track(wav_path, device)
    return _int(f), st


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work-dir", required=True)
    p.add_argument("--gpu", type=int, default=2)
    p.add_argument("--map-file", default="ts_map_refined.npy")
    p.add_argument("--spk-seconds", type=float, default=30.0)
    p.add_argument("--tempo", type=int, default=0,
                   help="1=节奏修正: 用参考 f0 + 把用户的 whisper/hubert "
                        "按逆映射搬到参考时间轴")
    p.add_argument("--octave", type=int, default=0,
                   help="1=八度对齐: softdtw 之后, 按 ts_map 逐帧配对双方 f0"
                        "(静音不计入), 取 L1 最小的整八度平移, f0 乘 2^k")
    p.add_argument("--f0-mode", default="crepe",
                   choices=("crepe", "rmvpe", "hybrid"),
                   help="f0 提取器: crepe=线上现状; rmvpe; hybrid=crepe 为主曲线, "
                        "rmvpe 判整八度, 若相差>=1 个八度则把 crepe 平移过去")
    args = p.parse_args()
    tempo = bool(args.tempo)
    octave_on = bool(args.octave)
    t0 = time.time()
    work = Path(args.work_dir)
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(args.gpu)
    ac.DEVICE = device

    stem = json.loads((work / "pair_meta.json").read_text(encoding="utf-8"))["stem"]
    user_wav = work / "target_input.wav"
    ref_wav = work / "reference_input.wav"

    ns = argparse.Namespace(
        config=str(ROOT / "samoye/configs/sovits_spk_1700h.yaml"),
        model=str(ROOT / "samoye/vits_pretrain/sovits_spk_1700h_0020.pt"),
        whisper_ckpt=str(ROOT / "samoye/whisper_pretrain/large-v2.pt"),
        hubert_ckpt=str(ROOT / "samoye/hubert_pretrain/hubert-soft-0d54a1f4.pt"),
        spk_encoder="inner")
    md = ac.load_models(ns)

    f0_user, f0s_user = extract_f0_by_mode(user_wav, args.f0_mode, device)
    f0_ref, f0s_ref = extract_f0_by_mode(ref_wav, args.f0_mode, device)
    n_user = len(f0_user)
    if len(f0_user) == 0 or len(f0_ref) == 0:
        raise ValueError("empty pitch track")

    amap = np.load(work / args.map_file).astype(np.int64)
    ppg = ac.extract_ppg(md["whisper"], str(user_wav))
    vec = ac.extract_vec(md["hubert"], str(user_wav))

    extra = {}
    if tempo:
        # ---- 节奏修正: 参考时间轴 + 参考 f0, 用户内容特征逆映射过来 ----
        feat_ref = np.load(work / "reference_feature.npy")
        n_ref25 = int(feat_ref.shape[0])
        inv, env25, j_lo, j_hi = build_inverse_map(amap, n_user // 4, n_ref25)
        # extract_ppg/extract_vec 是 50Hz(hop 320), 逆映射网格 25Hz -> ratio 2
        ppg = warp_features(ppg, inv, fps_ratio=2)
        vec = warp_features(vec, inv, fps_ratio=2)
        # 输出时间轴 = 参考 100Hz 帧(每 25Hz 帧 4 个), f0 直接用参考 f0。
        # 注意不能用 ppg.shape[0](50Hz, 只有 2/25Hz), 否则输出时长少一半。
        n_out = int(len(inv) * 4)
        f0_out = np.zeros(n_out, dtype=np.float32)
        take = min(n_out, len(f0_ref))
        f0_out[:take] = f0_ref[:take]
        # 用户那边完全没覆盖的参考帧(门控剔除/用户录音过短) -> 静音
        env = np.zeros(n_out, dtype=np.float32)
        env_ne = min(n_out, 4 * len(env25))
        env[:env_ne] = np.repeat(env25, 4)[:env_ne]
        f0_out *= env
        n_over = int((f0_out > 0).sum())
        extra = {"tempo_mode": True, "ref_frames": int(n_ref25),
                 "ref_span_frames": [j_lo, j_hi],
                 "out_frames": int(n_out)}
    else:
        # 映射参考 f0 到目标时间轴: 100Hz 帧 i -> 25Hz 帧 i//4 -> map -> 100Hz j*4+i%4
        i = np.arange(n_user)
        t = np.clip(i // 4, 0, len(amap) - 1)
        j = np.clip(amap[t] * 4 + (i % 4), 0, len(f0_ref) - 1)
        ref_vals = f0_ref[j]
        covered = ((i // 4) < len(amap)) & (amap[t] >= 0)
        voiced_ref = ref_vals > 0
        f0_out = f0_user.copy()
        f0_out[covered & voiced_ref] = ref_vals[covered & voiced_ref]
        n_over = int((covered & voiced_ref).sum())
        extra = {"tempo_mode": False}

    oct_stats = None
    if octave_on:
        # ---- 八度对齐(softdtw 之后): ts_map 已把时间对齐, 逐帧配对双方
        # f0(静音/门控剔除不计入), 取 L1 最小的整八度平移, f0 乘 2^k ----
        k, oct_stats = octave_shift_l1(f0_user, f0_ref, amap, max_k=2)
        f0_out = scale_f0(f0_out, k)
        oct_stats["mode"] = "tempo" if tempo else "default"
        extra["octave"] = oct_stats

    spk = work / "_spk_samoye.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(user_wav), "-vn",
                    "-t", "%.1f" % max(args.spk_seconds, 1.0), "-ac", "1",
                    "-ar", "16000", "-c:a", "pcm_s16le", str(spk)], check=True)
    out = ac.svc_infer(md["model"], [str(spk)],
                       torch.FloatTensor(f0_out),
                       torch.FloatTensor(np.repeat(ppg, 2, 0)),
                       torch.FloatTensor(np.repeat(vec, 2, 0)),
                       md["hp"], ac.DEVICE)
    out = np.clip(out, -1, 1)
    sr_out = int(md["hp"].data.sampling_rate)
    dst = work / f"{stem}_samoye_refined.wav"
    sf.write(str(dst), (out * 32767).astype(np.int16), sr_out)
    stats = {
        "stem": stem, "output": str(dst), "sr": sr_out,
        "seconds": round(len(out) / sr_out, 1),
        "f0_frames_total": int(len(f0_out)),
        "f0_frames_overwritten": n_over,
        "f0_overwrite_fraction": round(n_over / max(len(f0_out), 1), 3),
        "user_f0_voiced_fraction": round(float((f0_user > 0).mean()), 3),
        "wall_seconds": round(time.time() - t0, 1),
        "f0_mode": args.f0_mode,
        **extra,
    }
    if f0s_ref is not None:
        stats["f0_extractor_ref"] = f0s_ref
    if f0s_user is not None:
        stats["f0_extractor_user"] = f0s_user
    if oct_stats is not None:
        stats["octave"] = oct_stats
    (work / "samoye_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"ok": True, **stats}, ensure_ascii=False))


if __name__ == "__main__":
    main()
