"""混合 f0 提取: crepe 微曲线 + rmvpe 八度仲裁。

设计要点
- crepe 音质最好(pitch 微颤/轮廓细), 但会整段错一个八度;
- rmvpe 八度稳, 但微曲线平, 直接换会让 vocoder 输入分布漂移 -> 音质降;
- 故: 以 crepe 为底, 只在"crepe 与 rmvpe 相差整八度"的帧上把 crepe 乘以 2^-k,
  即保留 crepe 的形状、只把八度层级拨正。

对外接口
    extract(path_or_audio, device) -> dict
        {'f0': np.float32[T] @100Hz, 'crepe': ..., 'rmvpe': ...,
         'periodicity': ..., 'k': int8[T], 'switched': float}
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

F0_MIN = 50.0
F0_MAX = 1000.0
HOP = 160          # 100 Hz 网格
SR = 16000

# samoye 目录里有 crepe / rmvpe / pitch 等本地包(含 .so), 必须先入 sys.path
SAMOYE_DIR = Path(__file__).resolve().parent.parent / "samoye"
if str(SAMOYE_DIR) not in sys.path:
    sys.path.insert(0, str(SAMOYE_DIR))


# --------------------------------------------------------------------------- #
# 单提取器
# --------------------------------------------------------------------------- #
def _to_16k(audio_path):
    """读成 16k mono float32（用 ffmpeg 解码, m4a 走 audioread 太慢）。"""
    import subprocess
    import numpy as np
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(audio_path), "-f", "f32le",
         "-ac", "1", "-ar", str(SR), "-"],
        check=True, stdout=subprocess.PIPE).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def crepe_f0(y16, device="cuda", return_periodicity=True):
    """复刻 samoye/pitch/inference.py::compute_f0_sing 的口径。

    hop 320(50Hz) -> repeat 2 得 100Hz -> mean 滤波 5。
    不在此处做 periodicity 门限, 由调用方决定。
    """
    import torch
    import crepe

    audio = torch.tensor(np.copy(y16))[None]
    audio = audio + torch.randn_like(audio) * 0.001          # 与原实现一致
    pitch, per = crepe.predict(audio, SR, 320, F0_MIN, F0_MAX, "full",
                               batch_size=512, device=device,
                               return_periodicity=True)
    pitch = pitch.squeeze(0).cpu().numpy()
    per = per.squeeze(0).cpu().numpy()
    pitch = np.repeat(pitch, 2)                              # 320 -> 160
    per = np.repeat(per, 2)
    # 与原实现同口径的平滑; crepe.filter 要 tensor
    pt = torch.from_numpy(pitch.astype(np.float32))[None]
    qt = torch.from_numpy(per.astype(np.float32))[None]
    pitch = crepe.filter.mean(pt, 5).squeeze(0).cpu().numpy()
    per = crepe.filter.mean(qt, 5).squeeze(0).cpu().numpy()
    return pitch.astype(np.float32), per.astype(np.float32)


def rmvpe_f0(y16, device="cuda", viterbi=False, thred=0.03):
    """rmvpe 100Hz f0（hop 160）。"""
    import torch
    import sys
    from pathlib import Path
    samoye = Path(__file__).resolve().parent
    for cand in (samoye, samoye.parent / "samoye"):
        if (cand / "rmvpe" / "inference.py").exists():
            if str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
            break
    from rmvpe.inference import RMVPE
    import rmvpe.inference as ri

    ck = str(Path(ri.__file__).parent / "rmvpe.pt")
    model = getattr(rmvpe_f0, "_model", None)
    if model is None or str(getattr(model, "device", "")) != str(device):
        model = RMVPE(ck, device=device, hop_length=HOP)
        rmvpe_f0._model = model
    f0 = model.infer_from_audio(torch.tensor(np.copy(y16)), sample_rate=SR,
                                thred=thred, use_viterbi=viterbi)
    return f0.detach().cpu().numpy().astype(np.float32)


def pyin_f0(y16):
    import librosa
    v, _, _ = librosa.pyin(y16, fmin=65.0, fmax=F0_MAX, sr=SR,
                           frame_length=1024, hop_length=HOP)
    return np.nan_to_num(v, nan=0.0).astype(np.float32)


# --------------------------------------------------------------------------- #
# 八度仲裁
# --------------------------------------------------------------------------- #
def _median_filter_1d(x, win):
    if win <= 1:
        return x
    pad = win // 2
    xp = np.pad(x, pad, mode="edge")
    out = np.empty_like(x)
    for i in range(len(x)):
        out[i] = np.median(xp[i:i + win])
    return out


def octave_delta_k(f0_main, f0_ref_est, tol_st=3.0):
    """返回每帧的整八度修正量 k: main 应乘 2^-k 才是同一音高。

    仅当两者 voiced、且差值接近整八度(残差 <= tol_st 半音)时给非零 k。
    """
    n = min(len(f0_main), len(f0_ref_est))
    a, b = f0_main[:n], f0_ref_est[:n]
    k = np.zeros(n, dtype=np.int8)
    m = (a > 0) & (b > 0)
    if not m.any():
        return k
    d = 12.0 * np.log2(a[m] / b[m])          # 半音
    kk = np.rint(d / 12.0)
    ok = (np.abs(d - 12.0 * kk) <= tol_st) & (np.abs(kk) >= 1)
    k[m] = np.where(ok, kk, 0).astype(np.int8)
    return k


def _pad_to(x, n):
    """把较短的帧序列补到长度 n（边缘重复，避免 1~2 帧长度差不影响整段）。"""
    x = np.asarray(x, dtype=np.float32)
    if len(x) >= n:
        return x[:n]
    return np.concatenate([x, np.repeat(x[-1:], n - len(x))])


def _fill_gaps(k, max_gap=200):
    """把被同值 k 夹住的小空洞(全是 0)填成该值。

    rmvpe 在某些低音段整段静音(实测 445425 段内 voiced 仅 33%), 会让
    整段注错的 k 变成一片 0/邻居混杂的碎片 —— 时间上相邻的帧本来就该
    属于同一段音高, 故按帧索引补洞。
    """
    k = k.copy()
    n = len(k)
    i = 0
    while i < n:
        if k[i] != 0:
            i += 1
            continue
        j = i
        while j < n and k[j] == 0:
            j += 1
        # 空洞 [i, j) 是否被同值夹住
        if i > 0 and j < n and k[i - 1] == k[j] and (j - i) <= max_gap:
            k[i:j] = k[i - 1]
        i = j
    return k


def track_simple(f0_main, f0_rmvpe, tol_st=3.0):
    """逐帧仲裁(网页「增强f0识别」口径, 无窗口共识/平滑/补洞)。

    crepe 为唯一曲线源; rmvpe 只当整八度判据:
      d = 12*log2(f_crepe/f_rmvpe);  round(d/12) 残差 <= tol_st 且 |k|>=1
      时把 crepe 乘 2^-k。返回 (f0, k, stats)。
    两个提取器帧数可能差 1~2 帧, k 补到 main 长度。
    """
    n = min(len(f0_main), len(f0_rmvpe))
    out = np.asarray(f0_main, dtype=np.float32).copy()
    a, b = f0_main[:n], f0_rmvpe[:n]
    m = (a > 0) & (b > 0)
    k_short = np.zeros(n, dtype=np.int8)
    if m.any():
        d = 12.0 * np.log2(a[m] / b[m])          # 半音
        kk = np.rint(d / 12.0)
        ok = (np.abs(d - 12.0 * kk) <= tol_st) & (np.abs(kk) >= 1)
        k_short[m] = np.where(ok, kk, 0).astype(np.int8)
    k = np.zeros(len(out), dtype=np.int8)
    k[:n] = k_short
    nz = (k != 0) & (out > 0)
    out[nz] = out[nz] * np.power(2.0, -k[nz].astype(np.float32))
    stats = {"mode": "hybrid", "frames": int(len(out)),
             "shifted_frames": int(nz.sum()),
             "shifted_ratio": round(float(nz.sum() / max(int((out > 0).sum()), 1)), 4),
             "k_hist": {str(i): int((k == i).sum()) for i in (-2, -1, 0, 1, 2)
                        if (k == i).any()}}
    return out.astype(np.float32), k, stats


def arbitrate(f0_main, f0_rmvpe, f0_pyin=None, require_pyin=False,
              tol_st=3.0, smooth=9, max_k=2, win=100, min_consensus=0.65,
              max_gap=2000):
    """crepe 为主, rmvpe 判八度。

    只用 rmvpe 做判决: pyin 在低音长音上自己会掉八度(实测 445425 某帧
    crepe 307Hz / rmvpe 307Hz / pyin 102Hz), 若拿它当闸门会把正确修正确掉。
    rmvpe 的孤立帧错误改由 1s 窗口共识度过滤: 窗内 rmvpe 判出的 k 需占
    该窗 voiced 判错的 min_consensus 以上, 才整窗采纳。
    """
    n = len(f0_main)
    f_rm = _pad_to(f0_rmvpe, n)
    k_r = octave_delta_k(f0_main, f_rm, tol_st)

    voiced = (f0_main > 0) & (f_rm > 0)      # 两边都可判定(rmvpe 有声)的帧
    k = np.zeros(n, dtype=np.int8)
    for s in range(0, n, win):
        e = min(n, s + win)
        kr = k_r[s:e]
        vw = int(voiced[s:e].sum())          # 分母: 可判定帧, 而非 crepe voiced
        if vw < win * 0.15:
            continue
        kk = int(np.bincount((kr[voiced[s:e]] + 6).astype(int), minlength=13).argmax()) - 6
        if kk == 0 or abs(kk) > max_k:
            continue
        # 分母/分子都限定在可判定帧上, 否则 kr==0 的未定帧会污染共识度
        sup = float((kr[voiced[s:e]] == kk).mean())
        if sup >= min_consensus:
            k[s:e] = np.where(kr == kk, kk, 0).astype(np.int8)

    # 补洞: rmvpe 静音造成的小空洞(<=2s)夹在同向判决之间时沿用该 k,
    # 否则整段八度错会留下碎片化的未修帧
    k = _fill_gaps(k, max_gap=max_gap)

    k = np.clip(k, -max_k, max_k)
    k = _median_filter_1d(k.astype(np.float32), smooth)
    k = np.rint(k).astype(np.int8)
    out = np.asarray(f0_main, dtype=np.float32).copy()
    nz = (k != 0) & (out > 0)
    out[nz] = out[nz] * np.power(2.0, -k[nz].astype(np.float32))
    return out.astype(np.float32), k


# --------------------------------------------------------------------------- #
# 组合
# --------------------------------------------------------------------------- #
def extract(path_or_audio, device="cuda", do_pyin=True, require_pyin=True,
            gate_periodicity=None):
    y = path_or_audio if isinstance(path_or_audio, np.ndarray) else _to_16k(path_or_audio)
    f_crepe, per = crepe_f0(y, device=device)
    f_rmvpe = rmvpe_f0(y, device=device)
    f_pyin = pyin_f0(y) if do_pyin else None

    base = f_crepe.copy()
    if gate_periodicity is not None:
        base[per < gate_periodicity] = 0.0

    f_hyb, k = arbitrate(base, f_rmvpe, f_pyin, require_pyin=require_pyin)
    n = min(len(f_hyb), len(f_rmvpe), len(f_pyin) if f_pyin is not None else 10 ** 9)
    voiced = int((base[:n] > 0).sum())
    sw = int(((k[:n] != 0) & (base[:n] > 0)).sum())
    return {
        "f0": f_hyb, "crepe": base, "crepe_raw": f_crepe, "rmvpe": f_rmvpe,
        "pyin": f_pyin, "periodicity": per, "k": k,
        "switched_frames": sw, "voiced_frames": voiced,
        "switched_ratio": (sw / voiced) if voiced else 0.0,
    }
