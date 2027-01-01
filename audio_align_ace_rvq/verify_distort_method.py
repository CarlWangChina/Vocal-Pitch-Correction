#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""核查 test_infer_rvq.py 的失真生成, 回答两个听感问题(全部实测, 不看注释)。

Q0 方法核对: 我的 timeshift/outtune 与训练数据(data/audio_timeshift|outtune)是否同一
   方法 —— 用训练种子公式重生成比 md5(字节级), 以及 outtune 的变调点密度对照。
Q1 跑调"变调点"是否落在长音中间: 用 f0 csv 复算 find_split_times, 对每个分割点比较
   断点前后 0.25s 的有声半音中值 Δ —— |Δ|>0.5st 说明该点与真实音高变化重合(真变调点),
   |Δ|<=0.5st 说明音高没变却换了移调(听感 = 变调点打在长音中间); 再从 outtune/ori 实测
   该处实际跳了几半音。
Q2 节奏偏移量级: 精确复算 timemap(只有奇数组内连接点动), 报 |d| 与段内速率变化;
   并给出按 timemap 解析计算的输出-源时间滞后曲线(lag 最大/中值)。
Q3 模型输出是否跟随 ot 槽节奏: 把"out 相对 ori 的实测局部滞后曲线"与"timemap 的解析
   滞后曲线"做相关(对照: timeshift_ref 应高相关, outtune_ref 应 ~0; 注意 out/ref 音高
   一致时才可用包络度量 —— outtune 改了音高, 它的列只作噪声底参考)。

环境: audio_edit env; 只读产物 + 少量 rubberband 复跑。
"""
from __future__ import annotations

import argparse
import hashlib
import os
import random
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_ACE = _HERE.parent / "audio_align_ace"
sys.path.insert(0, str(_ACE))

import test_align_common as common  # noqa: E402

common.add_paths()

from audio_make_outtune import build_bounds, find_split_times, parse_f0_csv  # noqa: E402
from audio_make_timeshift import gen_segment_bounds, gen_timemap, id_seed  # noqa: E402

SAMOYE_DIR = os.environ.get("SAMOYE_DIR", str(common.DEFAULT_ROOT / "samoye"))
if SAMOYE_DIR not in sys.path:
    sys.path.insert(0, SAMOYE_DIR)
import crepe  # noqa: E402
import torch  # noqa: E402

SR16 = common.SR16
DEV = "cuda:0"
HOP = 0.01          # f0 csv 帧间隔


# --------------------------------------------------------------------------- #
# 度量工具
# --------------------------------------------------------------------------- #
def env_at(wav, hop_s=0.001):
    wav = np.asarray(wav)
    h = int(round(hop_s * SR16))
    n = len(wav) // h
    return np.sqrt((wav[: n * h].reshape(n, h).astype(np.float64) ** 2).mean(1) + 1e-12)


def lag_curve(a, b, hop_s=1e-3, win_s=0.25, max_lag_s=0.7, min_corr=0.3):
    """b 相对 a 的局部时移曲线(秒, 正 = b 比 a 晚)。返回 (t_center_s, lag_s)。

    每 0.125s 一窗, np.correlate 一次给出 ±max_lag 内所有滞后。相关性 < min_corr 的窗丢弃。
    """
    ea, eb = env_at(a, hop_s), env_at(b, hop_s)
    n = min(len(ea), len(eb))
    W, L = int(win_s / hop_s), int(max_lag_s / hop_s)
    ts, lags = [], []
    for s in range(L, n - W - L, W // 2):
        xa = ea[s : s + W]
        xa = xa - xa.mean()
        if xa.std() < 1e-9:
            continue
        seg = eb[s - L : s + W + L]
        seg = seg - seg.mean()
        c = np.correlate(seg, xa, mode="valid") / (np.linalg.norm(xa) * np.linalg.norm(seg[:W]) + 1e-12)
        k = int(np.argmax(c))
        if c[k] < min_corr:
            continue
        ts.append((s + W / 2) * hop_s)
        lags.append((k - L) * hop_s)
    return np.asarray(ts), np.asarray(lags)


def lag_stats(a, b, **kw):
    ts, lags = lag_curve(a, b, **kw)
    if lags.size == 0:
        return dict(n=0)
    dev = lags - np.median(lags)
    return dict(n=int(lags.size), med=float(np.median(lags)) * 1000,
                absmax=float(np.abs(dev).max()) * 1000,
                p90=float(np.percentile(np.abs(dev), 90)) * 1000,
                rms=float(np.sqrt((dev ** 2).mean())) * 1000,
                ts=ts, dev=dev)


def crepe_f0(wav16):
    """同 audio_make_f0.compute_f0_sing(但不加 randn 噪声: 测量要稳定)。"""
    audio = torch.tensor(np.copy(np.asarray(wav16)).astype(np.float32))[None]
    p = crepe.predict(audio, SR16, 320, 50, 1000, "full", batch_size=512,
                      device=DEV, return_periodicity=False)
    p = np.repeat(p, 2, -1)
    p = crepe.filter.mean(p, 5).squeeze(0)
    if torch.is_tensor(p):
        p = p.detach().cpu().numpy()
    return np.nan_to_num(np.asarray(p).astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)


def st(px):
    px = np.asarray(px, dtype=np.float64)
    out = np.zeros_like(px)
    m = px > 0
    out[m] = 12 * np.log2(px[m])
    return out


def bin_median(px, hop_s=0.1):
    h = int(round(hop_s * 100))
    s = st(px)
    nb = len(s) // h
    out = np.full(nb, np.nan)
    for i in range(nb):
        seg = s[i * h : (i + 1) * h]
        seg = seg[seg != 0]
        if seg.size:
            out[i] = np.median(seg)
    return out


def step_count(a, b, thr=0.3):
    d = (b - a)
    d = d[~np.isnan(d)]
    if d.size < 2:
        return 0, np.nan, np.nan
    dd = np.diff(d)
    return int((np.abs(dd) > thr).sum()), float(np.median(np.abs(d))), float(np.abs(d).max())


def env_rms(w, hop_s=0.1):
    w = np.asarray(w)
    h = int(round(hop_s * 16000))
    n = len(w) // h
    return np.zeros(0) if n < 2 else np.sqrt((w[: n * h].astype(np.float64).reshape(n, h) ** 2).mean(1) + 1e-12)


def best_lag_corr(a, b, max_lag_s=1.0, hop_s=0.1):
    ea, eb = env_rms(a, hop_s), env_rms(b, hop_s)
    n = min(len(ea), len(eb))
    if n < 4:
        return 0.0, 0.0
    ea, eb = ea[:n] - ea[:n].mean(), eb[:n] - eb[:n].mean()
    L = int(max_lag_s / hop_s)
    best, bl = -2.0, 0
    for l in range(-L, L + 1):
        x, y = (ea[: n - l], eb[l:]) if l >= 0 else (ea[-l:], eb[: n + l])
        d = np.linalg.norm(x) * np.linalg.norm(y)
        if d < 1e-12:
            continue
        c = float((x * y).sum() / d)
        if c > best:
            best, bl = c, l
    return best, bl * hop_s


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()[:12]


def find_audio(d, sid):
    for ext in (".m4a", ".wav", ".mp3", ".flac"):
        p = Path(d) / f"{sid}{ext}"
        if p.exists():
            return p
    cand = list(Path(d).glob(f"{sid}.*"))
    return cand[0] if cand else Path(d) / f"{sid}.m4a"


def cut(wav, sec):
    return np.asarray(wav)[: int(sec * SR16)] if sec > 0 else np.asarray(wav)


def timemap_targets(bounds, n, cfg, rng):
    """复算 process_one 里的 timemap: 返回 (target 边界列表, 段数)。"""
    txt, n_seg = gen_timemap(bounds, n, SR16, cfg["max_shift"], rng)
    tgt = {}
    for ln in txt.strip().split("\n"):
        a, t = ln.split()
        tgt[int(a)] = int(t)
    return [tgt[b] for b in bounds], n_seg


def analytic_lag(bounds, target, t_src_s):
    """按 timemap 算: 源时间 t_src(秒) 对应的输出时间 T -> lag = T - t_src(秒)。"""
    sp = np.asarray(bounds, dtype=np.float64) / SR16
    tp = np.asarray(target, dtype=np.float64) / SR16
    T = np.interp(t_src_s, sp, tp)
    return T - np.asarray(t_src_s)


_TM_CACHE = {}


def tm_for(sid, ori, seed):
    """复算该曲在给定 seed 下的 timemap(与 process_one 同 rng 顺序)。返回 (x, bounds, tgt, glob)。"""
    key = (sid, seed)
    if key in _TM_CACHE:
        return _TM_CACHE[key]
    x = common.decode16(ori)
    n = len(x)
    rng_ = random.Random(seed)
    gs = common.TIMESHIFT_CFG.get("max_global_shift", 0.0)
    glob = int(round(rng_.uniform(-gs, gs) * SR16)) if gs > 0 else 0
    b = gen_segment_bounds(n, SR16, common.TIMESHIFT_CFG["min_seg_s"], rng_)
    tgt = None
    if len(b) >= 3:
        tgt, _ = timemap_targets(b, n, common.TIMESHIFT_CFG, rng_)
    _TM_CACHE[key] = (x, b, tgt, glob)
    return _TM_CACHE[key]


# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--infer-dir", default="/tmp/rvq_infer_18000")
    p.add_argument("--data-dir", default=str(common.DEFAULT_ROOT / "data"))
    p.add_argument("--ids", default="", help="逗号分隔; 空 = infer-dir 下所有 *.f0.csv")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seed-check", default="", help="对拍字节复现的 id")
    p.add_argument("--f0-max-sec", type=float, default=60.0,
                   help="crepe 类分析只取前 N 秒(crepe 慢; 0=全曲)")
    p.add_argument("--gpu", type=int, default=0)
    args = p.parse_args()
    global DEV
    DEV = f"cuda:{args.gpu}"

    infer = Path(args.infer_dir)
    data = Path(args.data_dir)
    ids = ([s.strip() for s in args.ids.split(",") if s.strip()] if args.ids
           else sorted(f.name[:-7] for f in infer.glob("*.f0.csv")))
    print(f"infer-dir={infer}\nids={ids}\n")

    # ================= Q0 =================
    print("=" * 100)
    print("Q0 方法核对: 与训练数据处理是不是同一套")
    print("=" * 100)
    print("  流程: 两边都调同一个 process_one + 同一 cfg(TIMESHIFT_CFG/OUTTUNE_CFG = argparse 默认值)")
    print("  决定性检验: 用训练种子公式重生成 -> 与训练数据里那份比 md5(字节级)")
    if args.seed_check:
        sid = args.seed_check
        ori = find_audio(data / "audio_ori", sid)
        tmp = Path("/tmp/seed_check")
        tmp.mkdir(parents=True, exist_ok=True)
        tr_ts = data / "audio_timeshift" / f"{sid}.m4a"
        tr_ot = data / "audio_outtune" / f"{sid}.m4a"
        for cand, tag in ((id_seed(sid, None), "id_seed(id)"),
                          (id_seed(sid, 0), "id_seed(id)^0"),
                          (7, "seed=7")):
            out = tmp / f"{sid}.ts.{tag.replace('=', '').replace('^', '_')}.m4a"
            try:
                common.gen_timeshift(ori, out, seed=cand)
                print(f"    timeshift  {tag:>16}: md5={md5(out)} 训练={md5(tr_ts)}"
                      f"  {'★字节一致' if md5(out) == md5(tr_ts) else '不同'}")
            except Exception as e:  # noqa: BLE001
                print(f"    timeshift {tag} 失败: {e}")
        for cand, tag in ((args.seed + ids.index(sid), f"base{args.seed}+idx"),
                          (args.seed, f"base{args.seed}"),
                          (id_seed(sid, None), "id_seed(id)")):
            out = tmp / f"{sid}.ot.{tag.replace('=', '').replace('^', '_')}.m4a"
            try:
                common.gen_outtune(ori, infer / f"{sid}.f0.csv", out, seed=cand)
                print(f"    outtune    {tag:>16}: md5={md5(out)} 训练={md5(tr_ot)}"
                      f"  {'★字节一致' if md5(out) == md5(tr_ot) else '不同'}")
            except Exception as e:  # noqa: BLE001
                print(f"    outtune {tag} 失败: {e}")

    print(f"\n  变调点密度(outtune 相对 ori; crepe 前 {args.f0_max_sec:.0f}s, 100ms 中值):")
    print(f"  {'id':>7} {'train: 点/min 中值st 最大st':>31}   {'mine: 点/min 中值st 最大st':>31}")
    for sid in ids:
        ori = find_audio(data / "audio_ori", sid)
        ao = bin_median(crepe_f0(cut(common.decode16(ori), args.f0_max_sec)))
        cols = []
        for src in (data / "audio_outtune" / f"{sid}.m4a", infer / f"{sid}.outtune.m4a"):
            if not Path(src).exists():
                cols.append("          (无)")
                continue
            au = bin_median(crepe_f0(cut(common.decode16(src), args.f0_max_sec)))
            n = min(len(ao), len(au))
            ns, med, mx = step_count(ao[:n], au[:n])
            cols.append(f"{ns / (n * 0.1) * 60:11.1f} {med:6.2f} {mx:6.2f}")
        print(f"  {sid:>7} {cols[0]:>31}   {cols[1]:>31}")

    # ================= Q1 =================
    print()
    print("=" * 100)
    print("Q1 跑调变调点是否落在长音中间")
    print("=" * 100)
    cfg = common.OUTTUNE_CFG
    print(f"  find_split_times(stable_ms={cfg['stable_ms']}, max_semitone={cfg['max_semitone']}): "
          f"200ms 滑窗内半音极差 < 0.5 才算稳定, 分割点 = 稳定片段结束处 = 移调改变处")
    print("  分类(定义无关, 只看实测音高): Δ = 断点后 0.25s 有声半音中值 - 断点前 0.25s")
    print("    |Δ| > 0.5st          -> 真变调点(与音高变化重合, 换移调是合理的)")
    print("    |Δ| <= 0.5st 且两窗都有声 -> 长音中间(音高没变却换了移调 = 听感问题)")
    print(f"  {'id':>7} {'f0源':>6} {'分割点':>7} {'真变调':>7} {'长音中间':>9} {'间隙':>6} "
          f"{'长音中间/有效':>13} {'断点前0.4s音高极差中值st':>22} {'实测跳变中值/最大st':>19}")
    for sid in ids:
        ori = find_audio(data / "audio_ori", sid)
        so = bin_median(crepe_f0(cut(common.decode16(ori), args.f0_max_sec))) if args.f0_max_sec else None
        for tag, csv in (("mine", infer / f"{sid}.f0.csv"), ("train", data / "audio_f0" / f"{sid}.csv")):
            if not csv.exists():
                continue
            f0 = parse_f0_csv(csv)
            s = st(f0)
            splits = find_split_times(f0, hop=HOP, stable_ms=cfg["stable_ms"] / 1000.0,
                                      max_semitone=cfg["max_semitone"])
            H, G = int(0.25 / HOP), int(0.15 / HOP)
            n_true = n_mid = n_gap = 0
            ranges, mid_ts = [], []
            for t in splits:
                i = int(round(t / HOP))
                pre = s[max(0, i - H - G) : max(0, i - G)]
                post = s[i + G : i + G + H]
                pre, post = pre[pre != 0], post[post != 0]
                if pre.size < 0.4 * H or post.size < 0.4 * H:
                    n_gap += 1
                    continue
                if abs(float(np.median(post) - np.median(pre))) > 0.5:
                    n_true += 1
                else:
                    n_mid += 1
                    mid_ts.append(t)
                    w = s[max(0, i - 40) : i]
                    w = w[w != 0]
                    if w.size:
                        ranges.append(float(w.max() - w.min()))
            eff = n_true + n_mid
            frac = f"{n_mid / eff * 100:.0f}% ({n_mid}/{eff})" if eff else "--"
            med_r = f"{np.median(ranges):.2f}" if ranges else "--"
            jump = "--"
            if tag == "mine" and so is not None and mid_ts:
                s_u = bin_median(crepe_f0(cut(common.decode16(infer / f"{sid}.outtune.m4a"),
                                              args.f0_max_sec)))
                n = min(len(so), len(s_u))
                off = s_u[:n] - so[:n]                       # outtune 实际施加的偏移(半音)
                steps = []
                for t in mid_ts:
                    b = int(round(t / 0.1))
                    a0, a1 = max(0, b - 4), max(0, b - 1)
                    c0, c1 = min(n, b + 1), min(n, b + 4)
                    if c1 <= c0 or a1 <= a0:
                        continue
                    x, y = off[a0:a1], off[c0:c1]
                    x, y = x[~np.isnan(x)], y[~np.isnan(y)]
                    if x.size and y.size:
                        steps.append(abs(float(np.median(y) - np.median(x))))
                if steps:
                    jump = f"{np.median(steps):.2f}/{np.max(steps):.2f} (n={len(steps)})"
            print(f"  {sid:>7} {tag:>6} {len(splits):>7} {n_true:>7} {n_mid:>9} {n_gap:>6} "
                  f"{frac:>13} {med_r:>22} {jump:>19}")

    # ================= Q2 =================
    print()
    print("=" * 100)
    print("Q2 节奏偏移量级")
    print("=" * 100)
    c = common.TIMESHIFT_CFG
    print(f"  cfg: min_seg_s={c['min_seg_s']} max_shift={c['max_shift']} "
          f"max_global_shift={c['max_global_shift']}  -> 段长 U[{c['min_seg_s']}, "
          f"{4 * c['min_seg_s']})s, 每 2 段一组, 只有组内连接点(奇数边界)平移 d=(la+lb)*k, "
          f"组两端不动 => 净零拉伸, 总时长不变")
    print(f"  {'id':>7} {'段数':>5} {'动点':>5} {'段长中值s':>9} {'|d|中值ms':>9} {'|d|最大ms':>9} "
          f"{'速率变化中值/最大':>16} {'解析lag 中值/最大ms':>19} {'整体平移ms':>10}")
    for sid in ids:
        ori = find_audio(data / "audio_ori", sid)
        x, b, tgt, glob = tm_for(sid, ori, args.seed)
        n = len(x)
        if tgt is None:
            print(f"  {sid:>7} {len(b) - 1:>5} (无内部连接点)")
            continue
        n_seg = len(b) - 1
        idx = [j for j in range(1, len(b) - 1) if j % 2 == 1]
        ds = [abs(tgt[j] - b[j]) / SR16 * 1000 for j in idx]
        rates = [abs(tgt[j] - b[j]) / (b[j] - b[j - 1]) for j in idx]
        segs = [(b[j + 1] - b[j]) / SR16 for j in range(len(b) - 1)]
        lg = analytic_lag(b, tgt, np.arange(0, n) / SR16)
        print(f"  {sid:>7} {n_seg:>5} {len(idx):>5} {np.median(segs):>9.3f} "
              f"{np.median(ds):>9.0f} {np.max(ds):>9.0f} "
              f"{np.median(rates):>7.3f}/{np.max(rates):<7.3f} "
              f"{np.median(np.abs(lg)) * 1000:>9.0f}/{np.max(np.abs(lg)) * 1000:<8.0f} "
              f"{glob / SR16 * 1000:>+10.0f}")

    # ================= Q3 =================
    print()
    print("=" * 100)
    print("Q3 模型输出是否跟随 ot 槽节奏")
    print("=" * 100)
    print("  A) 包络最佳滞后相关(1s 内搜索): out 与各参考; 参照系 = ori~timeshift(音高一致, 可用)")
    print(f"  {'id':>7} {'out~ori':>16} {'out~timeshift':>16} {'out~outtune':>16} "
          f"{'ori~timeshift':>16} {'ori~outtune':>16} {'out音高|Δ|-ori st':>18}")
    print("  B) 局部时移幅度(逐窗实测): 参考 ts~ori = 输入音频自身的节奏移动量;")
    print("     out~ori 若跟随 ot 节奏 -> 应接近参考行; out~ts 若跟随 ot -> 应接近噪声底")
    for sid in ids:
        out = infer / f"{sid}.out.wav"
        if not out.exists():
            continue
        ori_full = find_audio(data / "audio_ori", sid)
        a_out = common.decode16(out)
        # 参照音频用 *_ref.wav(与 out.wav 同窗口, 已裁开头静音) —— 直接拿原曲会差一个 trim
        ref = {}
        for tag, f in (("ori", infer / f"{sid}.ori_ref.wav"),
                       ("ts", infer / f"{sid}.timeshift_ref.wav"),
                       ("ot", infer / f"{sid}.outtune_ref.wav")):
            if f.exists():
                ref[tag] = common.decode16(f)
        if "ori" not in ref:
            continue
        x_full, b, tgt, _g = tm_for(sid, ori_full, args.seed)
        trim_s = (len(x_full) - len(ref["ori"])) / SR16          # out 窗口相对整曲的偏移
        n = min([len(a_out)] + [len(v) for v in ref.values()])
        a_out, ref = a_out[:n], {k: v[:n] for k, v in ref.items()}

        # A) 包络最佳滞后相关
        rows = {}
        for tag, nm in (("ori", "out~ori"), ("ts", "out~timeshift"), ("ot", "out~outtune")):
            if tag in ref:
                cc, ll = best_lag_corr(a_out, ref[tag])
                rows[nm] = f"{cc:6.3f}({ll * 1000:+.0f}ms)"
        for tag, nm in (("ts", "ori~timeshift"), ("ot", "ori~outtune")):
            if tag in ref:
                cc, ll = best_lag_corr(ref["ori"], ref[tag])
                rows[nm] = f"{cc:6.3f}({ll * 1000:+.0f}ms)"
        s_out = bin_median(crepe_f0(cut(a_out, args.f0_max_sec)))
        s_ori = bin_median(crepe_f0(cut(ref["ori"], args.f0_max_sec)))
        m = min(len(s_out), len(s_ori))
        ok = ~(np.isnan(s_out[:m]) | np.isnan(s_ori[:m]))
        d_pitch = float(np.median(np.abs(s_out[:m][ok] - s_ori[:m][ok]))) if ok.any() else np.nan
        print(f"  {sid:>7} {rows.get('out~ori', '--'):>16} {rows.get('out~timeshift', '--'):>16} "
              f"{rows.get('out~outtune', '--'):>16} {rows.get('ori~timeshift', '--'):>16} "
              f"{rows.get('ori~outtune', '--'):>16} {d_pitch:>18.2f}   (trim {trim_s:.1f}s)")

        # B) 局部时移幅度: 偏离整体平移后的 rms / 绝对最大 (ms)。
        #    只在音高一致的一对之间才可信(包络不被变调破坏); out 与 ori/timeshift 都是原音高。
        s_ts = lag_stats(ref["ori"], ref["ts"])
        s_oo = lag_stats(ref["ori"], a_out)
        s_ot = lag_stats(ref["ts"], a_out)
        s_nf = lag_stats(ref["ori"], ref["ot"])
        print(f"  {'':>7} 局部时移幅度(去整体平移, rms/最大 ms): "
              f"参考 ts~ori {s_ts['rms']:.0f}/{s_ts['absmax']:.0f}"
              f" | out~ori {s_oo['rms']:.0f}/{s_oo['absmax']:.0f}"
              f" | out~ts {s_ot['rms']:.0f}/{s_ot['absmax']:.0f}"
              f" | 噪声底(变调对) ori~ot {s_nf['rms']:.0f}/{s_nf['absmax']:.0f}"
              f"   (n={s_oo['n']} 窗)")


if __name__ == "__main__":
    main()
