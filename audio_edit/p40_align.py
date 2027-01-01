#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p40 单环境推理入口: 用户音频 + 参考音频 -> 对齐修正音频。

与 4090 上 pipeline_align_svc.py 的区别:
  - p40 只有一个 conda env(diffpitcher), whisper/hubert/vits/VAE/对齐模型全在里面,
    所以 RVQ 编码与 VAE 解码**不再 shell 到另一个 env**, 直接进程内调用。
  - 路径全部走 ROOT=/data/nfs/xiaoyu/audio_edit。

用法:
  python p40_align.py --user-audio A.m4a --ref-audio B.m4a --out-audio out.wav \
      [--no-svc] [--window-sec 30] [--overlap-sec 5] [--gpu 0]
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "audio_align_ace_rvq"))
sys.path.insert(0, str(ROOT / "audio_align_ace"))
sys.path.insert(0, str(ROOT / "script" / "data_preprocess"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

os.environ.setdefault("OMP_NUM_THREADS", "8")

import test_align_common as common  # noqa: E402
common.add_paths()
sys.path.insert(0, str(ROOT / "audio_align_ace_rvq"))

import dataset as _ds                                   # noqa: E402
import model as _md                                     # noqa: E402
from dataset import build_feature                       # noqa: E402
from model import RvqAlignConfig, RvqAlignModel         # noqa: E402
from samoye_feats import SamoyeExtractor                # noqa: E402
from vae_fsq import load_vae, decode_chunked, notch_filter, SR  # noqa: E402
from rvq_codebook import load_codebook, rvq_encode      # noqa: E402

assert "ace_rvq" in _md.__file__, f"model 解析错: {_md.__file__}"
assert "ace_rvq" in _ds.__file__, f"dataset 解析错: {_ds.__file__}"

SR16 = 16000
SR48 = 48000
MODEL_RATE = 25.0
DTW_HOP = 480          # align_enh 的 f0 帧 hop: 48k/480 = 100Hz


def load_align(ckpt, device):
    obj = torch.load(ckpt, map_location="cpu", weights_only=False)
    mc = obj["config"]["model"]
    cfg = RvqAlignConfig(
        d_model=mc["d_model"], n_head=mc["n_head"], n_enc_layers=mc["n_enc_layers"],
        n_dec_layers=mc["n_dec_layers"], d_ff=mc["d_ff"], dropout=mc["dropout"],
        ppg_dim=mc["ppg_dim"], vec_dim=mc["vec_dim"], mel_dim=mc["mel_dim"],
        latent_dim=mc["latent_dim"], num_quantizers=mc["num_quantizers"],
        codebook_size=mc["codebook_size"], f0_bins=mc["f0_bins"],
        rope_base=mc["rope_base"], max_seq_len=mc["max_seq_len"],
        rvq_codebook_path=str(ROOT / "audio_align_ace_rvq" / "rvq_codebook.npy"),
    )
    net = RvqAlignModel(cfg).to(device).eval()
    net.load_state_dict(obj["model"])
    return net, int(obj.get("step", 0)), cfg.latent_dim


def feats_of(extractor, wav16):
    f0, pd = extractor.f0(wav16)
    return {"ppg": extractor.ppg(wav16), "vec": extractor.vec(wav16),
            "f0": f0, "pd": pd, "mel": common.log_mel_np(wav16)}


def decode16_wav(p):
    """任意音频 -> 16k 单声道 float32。"""
    import subprocess
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        tmp = f.name
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(p), "-vn",
                    "-ac", "1", "-ar", str(SR16), "-c:a", "pcm_s16le", tmp], check=True)
    import soundfile as sf
    w, _ = sf.read(tmp, dtype="float32")
    os.unlink(tmp)
    return w


def _env_rms(x, hop=1600):
    """10Hz 包络。"""
    n = len(x) // hop
    return np.array([np.sqrt((x[i * hop:(i + 1) * hop] ** 2).mean())
                     for i in range(n)])


def _lead(x, thr=1e-3, hop=1600):
    e = _env_rms(x)
    i = 0
    while i < len(e) and e[i] < thr:
        i += 1
    return i * hop / 16000.0


def estimate_offset(w_user, w_ref, max_lag_s=3.0, extractor=None, log=None):
    """估计 user 与 ref 的起始偏移(秒)。

    用包络互相关粗扫(±max_lag_s), 再用 f0 曲线在 ±0.5s 内细化。
    返回 (offset_s, meta): user[0] 与 ref[offset_s] 内容对齐。
    >0 表示 ref 要往后跳 offset_s 才与 user 对上。
    """
    eu = _env_rms(w_user[int(_lead(w_user) * 16000):])
    er = _env_rms(w_ref[int(_lead(w_ref) * 16000):])
    n = min(len(eu), len(er))
    eu, er = eu[:n], er[:n]
    L = int(max_lag_s * 10)          # 包络 10Hz
    best = (-2.0, 0)
    for lag in range(-L, L + 1, 2):
        if lag >= 0:
            a, b = eu[lag:], er[:n - lag]
        else:
            a, b = eu[:n + lag], er[-lag:]
        m = min(len(a), len(b))
        if m < 50:
            continue
        c = float(np.corrcoef(a[:m], b[:m])[0, 1])
        if c > best[0]:
            best = (c, lag)
    if extractor is not None and log is not None:
        # f0 细化: 在包络峰 ±0.5s 内按 10ms 步进
        fu, _ = extractor.f0(w_user)
        fr, _ = extractor.f0(w_ref)

        def semi(f):
            s = 12 * np.log2(np.maximum(f, 1e-9) / 440.0)
            s[f <= 0] = np.nan
            return s
        su, sr_ = semi(fu), semi(fr)
        base = best[1] / 10.0        # 秒
        fine = (-2.0, base)
        for d in np.arange(-0.5, 0.5 + 0.01, 0.02):
            lag_s = base + d
            lag = int(round(lag_s * 100))
            if lag >= 0:
                a, b = su[lag:], sr_[:len(su) - lag]
            else:
                a, b = su[:len(su) + lag], sr_[-lag:]
            m = min(len(a), len(b))
            if m < 200:
                continue
            mm = ~(np.isnan(a[:m]) | np.isnan(b[:m]))
            if mm.sum() < 200:
                continue
            c = float(np.corrcoef(a[:m][mm], b[:m][mm])[0, 1])
            if c > fine[0]:
                fine = (c, lag_s)
        best = (fine[0], int(round(fine[1] * 10)))
        log.info("对齐估计: 包络峰 lag=%.2fs -> f0 细化 r=%.3f @ %.2fs",
                 base, fine[0], fine[1])
    return best[1] / 10.0, {"env_r": best[0]}


def estimate_key_shift(w_user, w_ref, offset_s, extractor=None, max_semi=24):
    """估计 ref 相对 user 的调差(半音)。用中位 f0 比(voiced 段)。"""
    if extractor is None:
        return 0.0
    off = int(offset_s * 16000)
    fu, _ = extractor.f0(w_user[off:])
    fr, _ = extractor.f0(w_ref[off:])
    vu = fu[fu > 0]
    vr = fr[fr > 0]
    if len(vu) < 50 or len(vr) < 50:
        return 0.0
    return float(12 * np.log2(np.median(vr) / np.median(vu)))


def estimate_time_stretch(w_user, w_ref, max_lag_s=5.0, log=None):
    """估计 user 相对 ref 的整体速度比。

    歌词相同但演唱速度不同时, 需要把 ref 时间轴拉伸到 user。
    方法: 在 user 的多个位置取 onset 探针(各 6s), 分别在 ref 全曲找最佳匹配位置,
    对 (user_t, ref_t) 锚点对做线性回归 -> 斜率即速度比(ref_t/user_t)。
    返回 (stretch, anchors): stretch = ref 时长应乘的系数。
    """
    def onset(x, hop=800):                      # 20Hz
        n = len(x) // hop
        e = np.array([np.sqrt((x[i * hop:(i + 1) * hop] ** 2).mean())
                      for i in range(n)])
        return np.maximum(np.diff(e), 0)

    ou, orr = onset(w_user), onset(w_ref)
    W = 120                                      # 6s 探针
    anchors = []
    span = min(len(ou), len(orr)) - W
    L = int(max_lag_s * 20)
    # 在 user 的 0%、25%、50%、75% 处取探针
    for frac in (0.0, 0.25, 0.5, 0.75):
        i = int(frac * span)
        probe = ou[i:i + W]
        ps = probe.std()
        if ps < 1e-6:
            continue
        best = (-2.0, 0)
        for j in range(max(0, i - L), min(len(orr) - W, i + L)):
            seg = orr[j:j + W]
            if seg.std() < 1e-6:
                continue
            c = float(np.corrcoef(probe, seg)[0, 1])
            if c > best[0]:
                best = (c, j)
        if best[0] > 0.25:                       # 只收可信锚点
            anchors.append((i / 20.0, best[1] / 20.0, best[0]))
    if len(anchors) < 2:
        return 1.0, anchors
    ut = np.array([a[0] for a in anchors])
    rt = np.array([a[1] for a in anchors])
    A = np.vstack([ut, np.ones_like(ut)]).T
    slope, intercept = np.linalg.lstsq(A, rt, rcond=None)[0]
    stretch = float(np.clip(slope, 0.5, 2.0))
    if log is not None:
        log.info("速度锚点: %s", ", ".join(
            f"(u{a[0]:.1f}s->r{a[1]:.1f}s r={a[2]:.2f})" for a in anchors))
        log.info("线性拟合: ref_t = %.3f * user_t + %.2f -> stretch=%.3f",
                 slope, intercept, stretch)
    return stretch, anchors


def time_stretch_wav(wav16, stretch, sr=SR16):
    """变速不变调: WSOLA(librosa.effects.time_stretch)。

    stretch = ref_t 对 user_t 的斜率 = ref 时长应乘的系数。
    librosa 的 rate 参数使 输出长度 ≈ 输入长度 / rate,
    所以要得到 长度 x stretch 的结果, 必须 rate = 1/stretch... 不对:
    输出长度 = len / rate  =>  欲 len*stretch  =>  rate = 1/stretch。
    """
    if abs(stretch - 1.0) < 0.01:
        return wav16
    import librosa
    out = librosa.effects.time_stretch(wav16.astype(np.float32), rate=1.0 / stretch)
    return out.astype(np.float32)


def grid_warp(w_user, w_ref, sr=SR16, hz=20.0):
    """在 20Hz 包络上网格搜索 t_ref = a*t_user + b, 返回 (a, b, (rms0,rms1), (on0,on1))。

    时间对齐必须靠"对音高不敏感"的包络; 单点滞后估计会被速度差带偏,
    所以直接在 (a,b) 平面上搜索, 取 rms+onset 综合最优。
    """
    def envs(y):
        hop = int(round(sr / hz))
        n = len(y) // hop
        if n < 20:
            return None, None
        fr = y[:n * hop].reshape(n, hop)
        rms = np.sqrt((fr ** 2).mean(1)).astype(np.float64)
        on = np.maximum(np.diff(rms, prepend=rms[0]), 0.0)
        out = []
        for e in (rms, np.convolve(on, np.ones(3) / 3, "same")):
            sd = e.std()
            out.append((e - e.mean()) / sd if sd > 1e-12 else e * 0.0)
        return out[0], out[1]

    ru, ou = envs(w_user)
    rr, orr = envs(w_ref)
    if ru is None or rr is None:
        return 1.0, 0.0, (0.0, 0.0), (0.0, 0.0)

    def score(eu, er, a, b):
        t = np.arange(len(eu)) / hz
        idx = (a * t + b) * hz
        w = np.interp(idx, np.arange(len(er)), er, left=0.0, right=0.0)
        if w.std() < 1e-9:
            return -2.0
        return float(np.corrcoef(eu, w)[0, 1])

    base_rms = score(ru, rr, 1.0, 0.0)
    base_on = score(ou, orr, 1.0, 0.0)
    best = (-2.0, 1.0, 0.0)
    for a in np.arange(0.60, 1.501, 0.02):
        for b in np.arange(-3.0, 3.01, 0.10):
            s = 0.5 * (score(ru, rr, a, b) + score(ou, orr, a, b))
            if s > best[0]:
                best = (s, float(a), float(b))
    a0, b0 = best[1], best[2]
    for a in np.arange(a0 - 0.03, a0 + 0.031, 0.005):
        for b in np.arange(b0 - 0.15, b0 + 0.151, 0.02):
            s = 0.5 * (score(ru, rr, a, b) + score(ou, orr, a, b))
            if s > best[0]:
                best = (s, float(a), float(b))
    a, b = best[1], best[2]
    return (a, b,
            (base_rms, score(ru, rr, a, b)),
            (base_on, score(ou, orr, a, b)))


def key_offset_semi(w_user, w_ref, sr=SR16):
    """时间已对齐的前提下, ref 相对 user 的整曲调差(半音)。

    用逐帧配对差值的中位数(而不是中位数之比) —— 配音有重叠段时更稳。
    """
    import librosa
    fmin, fmax = 60.0, 1200.0
    fu = librosa.pyin(w_user, fmin=fmin, fmax=fmax, sr=sr,
                      frame_length=1024, hop_length=sr // 100)[0]
    fr = librosa.pyin(w_ref, fmin=fmin, fmax=fmax, sr=sr,
                      frame_length=1024, hop_length=sr // 100)[0]
    n = min(len(fu), len(fr))
    fu, fr = fu[:n], fr[:n]
    m = np.isfinite(fu) & np.isfinite(fr) & (fu > 0) & (fr > 0)
    if m.sum() < 200:
        return 0.0
    d = 12 * np.log2(fr[m] / fu[m])
    return float(np.median(d))


def decode_wav_sr(p, sr):
    """任意音频 -> 指定采样率单声道 float32。"""
    import subprocess
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        tmp = f.name
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(p), "-vn",
                    "-ac", "1", "-ar", str(sr), "-c:a", "pcm_s16le", tmp],
                   check=True)
    import soundfile as sf
    w, _ = sf.read(tmp, dtype="float32")
    os.unlink(tmp)
    return w


def time_warp_ref(ref_path, w_user, a, b, sr=SR16, n_target=None):
    """按 t_ref = a*t_user + b 把 ref 平移到 user 时间轴(不动音高), 返回 sr 波形。

    n_target 必须显式给出(单位: 采样点@sr)。默认用 len(w_user) 只在
    w_user 与 sr 同采样率时成立; 跨采样率(如用 16k 的 w_user 生成 48k 的 ref)
    会按错误长度截断 —— ref 只剩 w_user 的采样点数 / sr 秒。
    """
    import librosa
    w = decode_wav_sr(ref_path, sr)
    if b >= 0:
        w = w[int(round(b * sr)):]
    else:
        w = np.concatenate([np.zeros(int(round(-b * sr)), np.float32), w])
    if abs(a - 1.0) > 1e-3:
        w = librosa.effects.time_stretch(w.astype(np.float32), rate=a)
    n = n_target if n_target is not None else len(w_user)
    if len(w) > n:
        w = w[:n]
    elif len(w) < n:
        w = np.pad(w, (0, n - len(w)))
    return w.astype(np.float32)


def apply_pitch(w, key_off, sr=SR16):
    """把 w 移 -key_off 半音(使 ref 落到 user 的调门)。"""
    if abs(key_off) <= 0.05:
        return w
    import librosa
    return librosa.effects.pitch_shift(w.astype(np.float32), sr=sr,
                                       n_steps=-key_off)


def warp_ref_file(ref_path, w_user, a, b, key_off, out_path, log=None,
                  sr=SR48):
    """按 t_ref = a*t_user + b 与整曲调差, 把 ref 规整到 user 的时间轴。

    sr 用 48k: ref 要交给 SVC, 在 48k 上做变速/移调才能保住音质;
    在 16k 上移调 11 个半音会明显劣化。
    n_target 由 user 时长推算, 不能直接复用 16k 的 w_user 长度。
    顺序: 平移(b) -> 变速不变调(rate=a) -> 移调(-key_off)。
    """
    import soundfile as sf

    dur_s = len(w_user) / float(SR16)          # w_user 恒为 16k
    n_target = int(round(dur_s * sr))
    w = time_warp_ref(ref_path, w_user, a, b, sr=sr, n_target=n_target)
    w = apply_pitch(w, key_off, sr=sr)
    sf.write(str(out_path), w, sr, subtype="PCM_16")
    if log is not None:
        log.info("规整 ref: 裁/补 %+.2fs, 变速 x%.3f, 移调 %+.2f 半音, %.1fs @%dk",
                 -b, a, -key_off, len(w) / sr, sr // 1000)
    return out_path


def f0_align_search(w_user, w_ref, sr=SR16):
    """用"扣掉整曲调差后的 f0 走向相关"搜索 t_ref = a*t_user + b。

    包络目标在停顿多/幅度平的片段会退化(实测 211734 从 0.36 到 0.41, 峰很平),
    f0 走向不会: 同歌词同旋律的跑调版, 扣掉常数调差后走向应当高度相关。
    返回 (a, b, base_score, best_score, key_off)。
    """
    import librosa
    hz = 100.0
    hop = int(sr / hz)

    def f0s(y):
        f = librosa.pyin(y, fmin=60, fmax=1200, sr=sr, frame_length=1024,
                         hop_length=hop)[0]
        s = 12 * np.log2(np.maximum(f, 1e-9) / 440.0)
        s[~np.isfinite(f)] = np.nan
        return s

    su, sref = f0s(w_user), f0s(w_ref)

    def score(a, b):
        idx = (np.arange(len(su)) / hz * a + b) * hz
        sw = np.interp(idx, np.arange(len(sref)), sref,
                       left=np.nan, right=np.nan)
        m = np.isfinite(su) & np.isfinite(sw)
        if m.sum() < 300:
            return -2.0, np.nan
        d = sw[m] - su[m]
        off = float(np.median(d))
        return (float(np.corrcoef(su[m] - np.median(su[m]),
                                  sw[m] - np.median(sw[m]))[0, 1]), off)

    base, _ = score(1.0, 0.0)
    best = (-2.0, 1.0, 0.0, np.nan)
    for a in np.arange(0.85, 1.161, 0.01):
        for b in np.arange(-3.0, 3.01, 0.05):
            s, off = score(a, b)
            if s > best[0]:
                best = (s, float(a), float(b), off)
    s, a, b, off = best
    # 细化
    for a2 in np.arange(a - 0.02, a + 0.021, 0.005):
        for b2 in np.arange(b - 0.1, b + 0.101, 0.02):
            s2, off2 = score(a2, b2)
            if s2 > s:
                s, a, b, off = s2, float(a2), float(b2), off2
    return a, b, base, s, float(off) if np.isfinite(off) else 0.0


def dtw_warp_ref(user_path, ref_path, out_path, log=None, key_off_semi=None,
                 band_rad=0.18):
    """用 f0 走向 DTW 把 ref 逐帧映射到 user 时间轴, 输出等长 48k 波形。

    与全局 (a,b) 的区别: (a,b) 只能表达"匀速变速+常量偏移", 长曲目里唱速漂移
    会残留 0.2~0.9s 误差, 而模型是逐帧跨注意力, 0.2s(~5 帧) 就足以取错参考帧。
    DTW 给出单调的非参数映射, 实测把 ref f0 走向与 user 的相关从 0.33~0.68
    提到 0.876~0.940。

    key_off_semi: 若给出, 只观测不施加(波形移调会毁共振峰); 移调由调用方在
    f0 标量上做。返回值 (输出路径, 自检信息) ; 失败返回 (None, {})。
    """
    import librosa
    import soundfile as sf
    from scipy.ndimage import median_filter

    try:
        wu = decode_wav_sr(user_path, SR48)
        wr = decode_wav_sr(ref_path, SR48)
    except Exception as e:
        if log:
            log.warning("align_enh: 解码失败 %s", e)
        return None, {}
    if len(wu) < SR48 or len(wr) < SR48:
        if log:
            log.warning("align_enh: 音频过短")
        return None, {}

    def f0_semi(y):
        f = librosa.pyin(y, fmin=60, fmax=1200, sr=SR48, frame_length=2048,
                         hop_length=DTW_HOP)[0]
        s = 12 * np.log2(np.maximum(f, 1e-9) / 440.0)
        s[~np.isfinite(f)] = np.nan
        return s

    def fill(x):
        ok = np.isfinite(x)
        if ok.sum() < 10:
            return np.zeros_like(x)
        idx = np.arange(len(x))
        return np.interp(idx, idx[ok], x[ok]).astype(np.float32)

    su, sref = f0_semi(wu), f0_semi(wr)
    du, dr = su[np.isfinite(su)], sref[np.isfinite(sref)]
    if len(du) < 50 or len(dr) < 50:
        if log:
            log.warning("align_enh: voiced 帧不足")
        return None, {}
    measured_off = float(np.median(du) - np.median(dr))     # user - ref
    su_n = fill(su); su_n -= np.median(su_n)
    sr_n = fill(sref); sr_n -= np.median(sr_n)

    try:
        _, wp = librosa.sequence.dtw(X=su_n[None, :], Y=sr_n[None, :],
                                     metric="euclidean", band_rad=band_rad,
                                     backtrack=True)
    except Exception as e:
        if log:
            log.warning("align_enh: DTW 失败 %s", e)
        return None, {}
    wp = np.array(wp)[::-1]
    i_idx, j_idx = wp[:, 0], wp[:, 1]
    m = np.full(len(su_n), np.nan)
    for t in range(len(su_n)):
        sel = j_idx[i_idx == t]
        if len(sel):
            m[t] = np.median(sel)
    ok = np.isfinite(m)
    if ok.sum() < 20:
        if log:
            log.warning("align_enh: 映射不足")
        return None, {}

    # 锚点平滑: DTW 在 f0 平段(静音/长音)上会走出"冻结N帧→跳N帧"的楼梯,
    # 直接逐帧插值渲染出来就是断续(实测 73% 样本冻结)。只信 voiced 帧的
    # 映射, 按 0.5s 分箱取中位做锚点, 单调样条插值成平滑曲线。
    from scipy.interpolate import PchipInterpolator
    voiced = np.isfinite(su)
    bin_s = 0.5
    n_bins = int(len(su_n) * DTW_HOP / SR48 / bin_s) + 1
    ts, ms = [], []
    for bi in range(n_bins):
        t0, t1 = int(bi * bin_s * SR48 / DTW_HOP), int((bi + 1) * bin_s * SR48 / DTW_HOP)
        sel = voiced[t0:t1] & ok[t0:t1]
        if sel.sum() < 5:
            continue
        ts.append(0.5 * (t0 + t1))
        ms.append(np.median(m[t0:t1][sel]))
    if len(ts) < 4:
        if log:
            log.warning("align_enh: voiced 锚点不足(%d)", len(ts))
        return None, {}
    ts_arr = np.asarray(ts, float)
    ms_arr = np.asarray(ms, float)
    ms_arr = np.maximum.accumulate(ms_arr)          # 锚点也强制单调
    ms_arr[0] = min(ms_arr[0], 0.0)                 # 起点对齐 0
    m = PchipInterpolator(ts_arr, ms_arr, extrapolate=True)(
        np.arange(len(su_n), dtype=float))
    m = np.clip(m, 0, len(sr_n) - 1)

    warped_semi = sr_n[np.clip(np.round(m).astype(int), 0, len(sr_n) - 1)]
    good = np.isfinite(su) & (m > 0)
    corr = float(np.corrcoef(su_n[good], warped_semi[good])[0, 1]) if good.sum() > 50 else float("nan")

    # 按映射重采样 ref 波形到 user 长度
    pos_s = m * DTW_HOP / SR48
    n_out = len(wu)
    src_t = np.interp(np.arange(n_out) / SR48,
                      np.arange(len(pos_s)) * (DTW_HOP / SR48), pos_s)
    src_t = np.clip(src_t, 0, (len(wr) - 1) / SR48)
    out_w = np.interp(src_t * SR48, np.arange(len(wr)), wr).astype(np.float32)
    sf.write(str(out_path), out_w, SR48, subtype="PCM_16")
    if log:
        log.info("align_enh: f0 走向相关 %.3f, 测出调差 %+.2f 半音, %.1fs -> %.1fs",
                 corr, -measured_off, len(wr) / SR48, len(out_w) / SR48)
    return out_path, {"dtw_f0_corr": round(corr, 3),
                      "dtw_key_offset_semitones": round(-measured_off, 2),
                      "dtw_out_s": round(len(out_w) / SR48, 2),
                      "dtw_band": band_rad}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--user-audio", required=True, help="跑调音频 -> ot 槽(节奏)")
    p.add_argument("--ref-audio", required=True, help="参考音频 -> ts 槽(音准), 默认先 SVC")
    p.add_argument("--out-audio", required=True)
    p.add_argument("--no-svc", action="store_true")
    p.add_argument("--spk-seconds", type=float, default=30.0)
    p.add_argument("--window-sec", type=float, default=30.0)
    p.add_argument("--overlap-sec", type=float, default=5.0)
    p.add_argument("--start-sec", type=float, default=0.0)
    p.add_argument("--max-seconds", type=float, default=0.0)
    p.add_argument("--ckpt", default=str(ROOT / "models/audio_align_ace_rvq/latest.pt"))
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--readout", default="proj", choices=["hard", "soft", "proj"])
    p.add_argument("--notch", default="250,500")
    p.add_argument("--auto-align", action="store_true",
                   help="自动估计 user/ref 的起始偏移与调差, 把 ref 对到 user 上")
    p.add_argument("--align-window", type=float, default=3.0,
                   help="(保留兼容, 网格搜索固定 ±3s)")
    p.add_argument("--align-key", action="store_true", default=True,
                   help="auto-align 时同时把 ref 调到 user 的调门(默认开)")
    p.add_argument("--no-align-key", dest="align_key", action="store_false",
                   help="关闭调门校正(仅修时间)")
    p.add_argument("--align-enh", action="store_true",
                   help="用 f0-DTW 把 ref 逐帧对齐到 user(比全局 a,b 精确; "
                        "需配合 --auto-align 或单独使用)")
    p.add_argument("--align-report", default="",
                   help="把估计出的时间/调差参数写到这个 json")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                        datefmt="%H:%M:%S")
    log = logging.getLogger("p40_align")
    for n in ("numba", "librosa", "matplotlib", "urllib3", "filelock"):
        logging.getLogger(n).setLevel(logging.WARNING)
    dev = f"cuda:{args.gpu}"
    t0 = time.time()

    user, ref = Path(args.user_audio), Path(args.ref_audio)
    for f in (user, ref):
        if not f.is_file():
            raise SystemExit(f"音频不存在: {f}")

    # ---- 0. auto-align: 先把 ref 规整到 user 的时间轴与调门(在 SVC 之前做) ----
    # 顺序必须是 warp 原始 ref -> SVC。若先 SVC 再 warp, 变速/移调会作用在
    # 已经换过音色的 16k 音频上, 既损失音质又让 SVC 的 f0 参考失真
    # (实测 211734: 先 SVC 后 warp 的 vs_ref 相关 -0.138, 先 warp 后 SVC 为 +0.369)。
    work = Path(args.out_audio).parent
    work.mkdir(parents=True, exist_ok=True)
    ref_in = ref
    align_meta = {}
    off_user = 0
    off_ref = 0
    if args.auto_align:
        log.info("自动对齐: f0 走向搜索(时间映射+调差) ...")
        w_user0 = decode16_wav(user)
        a, b, s0, s1, key_off = f0_align_search(w_user0, decode16_wav(ref_in))
        align_meta = {"a": round(a, 4), "b": round(b, 3),
                      "f0_shape_base": round(s0, 4),
                      "f0_shape_best": round(s1, 4),
                      "key_offset_semitones": round(key_off, 2)}
        log.info("自动对齐: a=%.3f b=%+.2fs | f0 走向相关 %.3f->%.3f | 调差 %+.2f 半音",
                 a, b, s0, s1, key_off)
        if abs(a - 1.0) > 1e-3 or abs(b) > 1e-3 or abs(key_off) > 0.05:
            # align_enh 会接手调门校正(只在 f0 标量上做), 这里就只修时间,
            # 避免 48k 波形移调毁共振峰, 也避免移两次。
            warp_key = 0.0 if args.align_enh else key_off
            ref_in = warp_ref_file(ref, w_user0, a, b, warp_key,
                                   work / "ref_aligned_input.wav", log,
                                   sr=SR48)
            align_meta["warped_ref"] = ref_in.name
            align_meta["warp_key_applied"] = round(warp_key, 2)
            log.info("已规整 ref(原始音频) -> %s", ref_in.name)
        del w_user0

    # ---- 0b. align_enh: f0-DTW 逐帧对齐(取代上面的全局 a,b) ----
    # 全局 (a,b) 只能拟合"匀速变速+常量偏移", 长曲目里唱速会漂移, 残留 0.2~0.9s
    # 足以让逐帧跨注意力取错参考帧。DTW 用 f0 走向做单调映射。
    if args.align_enh:
        import json as _json
        log.info("align_enh: f0-DTW 逐帧对齐 ...")
        w_user0 = decode16_wav(user)
        nw, rep = dtw_warp_ref(user, ref if ref_in is ref else ref_in,
                               out_path=work / "ref_dtw.wav", log=log)
        if nw is not None:
            ref_in = nw
            align_meta.update(rep)
            align_meta["align_enh"] = True
            # 移调量用"对齐后 ref 实测"的值: DTW 后会比 f0_align_search 略准,
            # 且平滑过(不受个别跑音帧影响)
            if rep.get("dtw_key_offset_semitones") is not None:
                align_meta["key_offset_semitones"] = rep["dtw_key_offset_semitones"]
            log.info("align_enh: 完成 -> %s", ref_in.name)
        else:
            log.warning("align_enh: 失败, 回退到 %s", ref_in.name)
        del w_user0

    if args.align_report and align_meta:
        import json as _json
        Path(args.align_report).write_text(
            _json.dumps(align_meta, ensure_ascii=False, indent=2))

    # ---- 1. SVC: 内容=参考, 音色=用户 ----
    if not args.no_svc:
        import audio_convert as ac
        from types import SimpleNamespace
        ac.DEVICE = torch.device(dev)
        ns = SimpleNamespace(
            config=str(ROOT / "samoye/configs/sovits_spk_1700h.yaml"),
            model=str(ROOT / "samoye/vits_pretrain/sovits_spk_1700h_0020.pt"),
            whisper_ckpt=str(ROOT / "samoye/whisper_pretrain/large-v2.pt"),
            hubert_ckpt=str(ROOT / "samoye/hubert_pretrain/hubert-soft-0d54a1f4.pt"),
            spk_encoder="inner")
        log.info("加载 samoye SVC ...")
        models = ac.load_models(ns)
        spk = user
        if args.spk_seconds > 0:
            spk = work / "_spk.wav"
            import subprocess
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(user), "-vn",
                            "-t", f"{args.spk_seconds:.1f}", "-ac", "1", "-ar", str(SR16),
                            "-c:a", "pcm_s16le", str(spk)], check=True)
        log.info("SVC: 内容=%s 音色=%s", ref_in.name, spk.name)
        # 必须用 ref_in(对齐后的参考), 不是原始 ref。之前这里用 ref 让
        # auto_align/align_enh 的结果被整体丢弃, 特征仍来自未对齐的音频。
        ppg = ac.extract_ppg(models["whisper"], str(ref_in))
        vec = ac.extract_vec(models["hubert"], str(ref_in))
        f0 = ac.extract_pitch(str(ref_in))
        # 移调只作用于 f0 标量(不动波形/共振峰); warp_ref_file 已做过波形移调,
        # 这里只在 align_enh 接管时补 f0 移调, 避免移两次。
        if args.align_enh and align_meta.get("key_offset_semitones") is not None:
            r = 2.0 ** (-float(align_meta["key_offset_semitones"]) / 12.0)
            f0 = np.asarray(f0, dtype=np.float32) * r
            log.info("SVC: f0 移调 x%.4f (%+.2f 半音)", r,
                     -float(align_meta["key_offset_semitones"]))
        out = ac.svc_infer(models["model"], [str(spk)],
                           torch.FloatTensor(f0),
                           torch.FloatTensor(np.repeat(ppg, 2, 0)),
                           torch.FloatTensor(np.repeat(vec, 2, 0)),
                           models["hp"], ac.DEVICE)
        ref_in = work / "ref_svc.wav"
        import soundfile as sf
        sf.write(str(ref_in), (np.clip(out, -1, 1) * 32767).astype(np.int16),
                 int(models["hp"].data.sampling_rate))
        log.info("SVC 完成: %s (%.1fs)", ref_in.name, time.time() - t0)
        del models
        torch.cuda.empty_cache()

    # ---- 2. 16k 解码 + 裁静音(对齐已在第 0 步完成) ----
    w_user = decode16_wav(user)
    w_ref = decode16_wav(ref_in)

    trim = common.leading_silence_seconds(w_user[off_user:], w_ref[off_ref:],
                                          SR16, 1e-3)
    off = (int(trim * SR16) + int(max(0.0, args.start_sec) * SR16))
    n = min(len(w_user) - off_user, len(w_ref) - off_ref) - off
    if args.max_seconds > 0:
        n = min(n, int(args.max_seconds * SR16))
    w_user_seg = w_user[off_user + off: off_user + off + n]
    w_ref_seg = w_ref[off_ref + off: off_ref + off + n]
    skip_user = (off_user + off) / SR16
    skip_ref = (off_ref + off) / SR16
    dur_s = n / SR16
    log.info("窗口: user 起点 %.2fs ref 起点 %.2fs 长度 %.2fs",
             skip_user, skip_ref, dur_s)

    # ---- 3. 特征 ----
    log.info("加载特征提取器 ...")
    ext = SamoyeExtractor(ROOT / "samoye", device=dev, need=("ppg", "vec", "f0"))
    f_ot = feats_of(ext, w_user_seg)   # 用户 -> ot
    f_ts = feats_of(ext, w_ref_seg)    # 参考(已 SVC+对齐+移调) -> ts
    del ext
    torch.cuda.empty_cache()
    T = min(len(f_ot["ppg"]), len(f_ts["ppg"])) // 2
    feat_ot = build_feature(f_ot, T)
    feat_ts = build_feature(f_ts, T)
    log.info("25Hz 网格: %d 帧 (%.2fs)", T, T / MODEL_RATE)

    # ---- 4. RVQ 编码(同进程: 48k 立体声 -> VAE latent -> 码) ----
    log.info("加载 VAE + 码本 ...")
    from vae_fsq import encode_chunked
    vae = load_vae(device=dev, dtype="float32")
    codebook = load_codebook(str(ROOT / "audio_align_ace_rvq/rvq_codebook.npy"), device=dev)

    def enc(audio_path, start_sec, dur_sec, name):
        """复刻 rvq_encode_cli: 48k 立体声 -> encode_chunked -> rvq_encode。"""
        wav48 = np.asarray(common.decode48_stereo(audio_path))
        a = int(start_sec * SR)
        seg = wav48[:, a:a + int(dur_sec * SR)]
        t = torch.from_numpy(np.ascontiguousarray(seg)).float().to(dev)
        with torch.no_grad():
            lat = encode_chunked(t, vae, torch.float32)
        codes = rvq_encode(lat, codebook)
        log.info("RVQ %-3s: codes=%s lat=%s", name, codes.shape, tuple(lat.shape))
        return codes

    codes_ot = enc(user, skip_user, dur_s, "ot")
    codes_ts = enc(ref_in, skip_ref, dur_s, "ts")
    Tc = min(T, codes_ot.shape[1], codes_ts.shape[1])
    log.info("对齐到 %d 帧", Tc)

    # 6. 滑窗 generate(codes 从 (Q,T) 转成模型要的 (B,T,Q))
    net, step, latent_dim = load_align(args.ckpt, dev)
    log.info("对齐模型 step=%d", step)
    win = int(round(args.window_sec * MODEL_RATE))
    ov = int(round(args.overlap_sec * MODEL_RATE))
    # 窗口切分的三条约束(踩过的坑):
    #  1) 累积窗口的时间轴必须从 0 连续, 不能像旧写法那样从 Tc-ov 反推(会漏掉尾部);
    #  2) 取 cover 而不是固定 win: 末窗只覆盖剩余部分, 减少自回归跑偏的机会;
    #  3) 交叉淡化权重按"本窗在重叠区的真实位置"算, 旧写法用一个 k 同时处理头尾,
    #     导致窗首窗尾权重与相邻窗不互补(重叠区被单窗结果主导), 拼接处出现跳变。
    if Tc <= win:
        starts = [0]
        covers = [Tc]
    else:
        starts = list(range(0, Tc - ov, win - ov))
        covers = [min(win, Tc - s) for s in starts]
        if Tc - (starts[-1] + covers[-1]) > 0:
            covers[-1] = Tc - starts[-1]
    acc = np.zeros((Tc, latent_dim), dtype=np.float64)
    wsum = np.zeros(Tc, dtype=np.float64)
    codes_ts_t, codes_ot_t = codes_ts.T, codes_ot.T      # (T,Q)
    for i, s in enumerate(starts):
        e = min(s + covers[i], Tc)
        with torch.no_grad():
            _, _, lat = net.generate(
                torch.from_numpy(feat_ts[s:e]).float().unsqueeze(0).to(dev),
                torch.from_numpy(feat_ot[s:e]).float().unsqueeze(0).to(dev),
                torch.from_numpy(codes_ts_t[s:e]).long().unsqueeze(0).to(dev),
                torch.from_numpy(codes_ot_t[s:e]).long().unsqueeze(0).to(dev),
                readout=args.readout)
        ln = lat[0].cpu().numpy().astype(np.float64)
        nseg = e - s
        w = np.ones(nseg)
        # 头部重叠: 本窗与前窗在 [s, prev_e) 这一段
        if i > 0:
            hk = min(prev_e - s, nseg)
            if hk > 0:
                w[:hk] = np.linspace(0, 1, hk, endpoint=False)
        # 尾部重叠: 本窗与后窗在 [next_s, e) 这一段
        if i < len(starts) - 1:
            tk = min(e - starts[i + 1], nseg)
            if tk > 0:
                w[nseg - tk:] = np.linspace(1, 0, tk, endpoint=False)
        acc[s:e] += ln * w[:, None]
        wsum[s:e] += w
        prev_e = e
        log.info("  窗 %d/%d [%d,%d) 覆盖 %.1fs", i + 1, len(starts), s, e, nseg / MODEL_RATE)
    latent = (acc / np.maximum(wsum, 1e-8)[:, None]).astype(np.float32)

    # ---- 6. VAE 解码 ----
    log.info("VAE 解码 ...")
    wav = decode_chunked(torch.from_numpy(latent).float().to(dev), vae, dtype=torch.float32)
    if args.notch:
        wav = notch_filter(wav, [float(x) for x in args.notch.split(",") if x.strip()])
    import soundfile as sf
    Path(args.out_audio).parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.out_audio, wav.T.cpu().numpy(), SR)
    log.info("完成: %s (%.2fs, 总耗时 %.1fs)", args.out_audio, wav.shape[-1] / SR,
             time.time() - t0)


if __name__ == "__main__":
    main()
