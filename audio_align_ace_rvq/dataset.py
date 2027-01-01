#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""audio_align_ace_rvq 数据加载: 特征贴到 25Hz 模型网格, RVQ 码 + f0 做训练目标。

原生帧率: ppg/vec 50Hz, f0/pd 100Hz, mel 100Hz, rvq_codes 25Hz(VAE latent)。
模型网格 = 25Hz(RVQ 码帧数是基准, 永远不重采样): ppg/vec 池 2, f0/pd/mel 池 4。f0 取 log1p。
与 audio_align_ace/dataset.py 的差别: 目标从 fsq_codes(T,64) 换成 rvq_codes(Q,T) +
encoder 输入加 codes_ts/codes_ot。
"""
from __future__ import annotations

import os
import ast
import io
import struct
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

MODEL_RATE = 25.0
FEAT_RATE = 50.0
F0_RATE = 100.0
MEL_RATE = 100.0

R_FEAT = int(FEAT_RATE / MODEL_RATE)   # 2
R_F0 = int(F0_RATE / MODEL_RATE)       # 4
R_MEL = int(MEL_RATE / MODEL_RATE)     # 4

PPG_DIM = 1280
VEC_DIM = 256
MEL_DIM = 100
FEAT_DIM = PPG_DIM + VEC_DIM + 2 + MEL_DIM   # 1638, 顺序 [ppg, vec, f0, pd, mel]

# ---- f0 离散化(输出头) ----
F0_MIN = 50.0
F0_MAX = 1000.0          # crepe fmin/fmax
N_F0_BINS = 256          # 有声音的 f0 bin 数(log2 均匀)
F0_BINS = N_F0_BINS + 1  # 0 = unvoiced, 1..N_F0_BINS = voiced
PD_THR = 0.05            # crepe periodicity > 此值判为 voiced


def _pool(x: np.ndarray, r: int, n: int) -> np.ndarray:
    """把 (T', ...) 池化 r 倍到 n 帧: 多裁少补, 再 (n, r, ...) 均值。"""
    x = np.asarray(x)
    target = n * r
    if x.shape[0] > target:
        x = x[:target]
    elif x.shape[0] < target:
        pad = np.repeat(x[-1:], target - x.shape[0], axis=0) if x.shape[0] else np.zeros(
            (target,) + x.shape[1:], dtype=x.dtype)
        x = np.concatenate([x, pad], axis=0)
    return x.reshape(n, r, *x.shape[1:]).mean(axis=1)


def build_feature(x: dict, n: int) -> np.ndarray:
    """把一个数据集 npz 的内容贴到 25Hz 网格, 拼成 (n, FEAT_DIM) float32。
    通道顺序 [ppg, vec, f0, pd, mel]。f0 取 log1p; mel 已是 dB(log 谱)。

    兼容两种缓存网格: 旧缓存 ppg/vec/mel 是原生率(50/50/100Hz), 新缓存
    (ext, 2026-10-15 起)为省体积直接按 25Hz 模型网格落盘 —— meta.grid_fused=true 时
    ppg/vec 已是 25Hz、mel 已是 25Hz、f0/pd 仍 100Hz。识别用数组长度对齐关系,
    比读 meta 更稳: ppg 长度 == 目标帧数 n*r 就是原生率, == n 就是已融合。
    """
    ppg, vec, mel = x["ppg"], x["vec"], x["mel"]
    # 网格自动识别: 目标 25Hz 帧 n。原生率缓存里 ppg 长度是 2n(50Hz); 融合缓存里就是 n。
    # 用 >= 判断(有的 id 末尾特征比 rvq 多 1-2 帧), 并以 ppg 为准(vec/mel 同融合状态)。
    fused = ppg.shape[0] < n * R_FEAT
    if fused:
        ppg = _pool(ppg.astype(np.float32), 1, n)
        vec = _pool(vec.astype(np.float32), 1, n)
        mel = _pool(mel.astype(np.float32), 1, n) if mel.shape[0] < n * R_MEL else \
            _pool(mel.astype(np.float32), R_MEL, n)
    else:
        ppg = _pool(ppg.astype(np.float32), R_FEAT, n)
        vec = _pool(vec.astype(np.float32), R_FEAT, n)
        mel = _pool(mel.astype(np.float32), R_MEL, n)
    f0 = _pool(x["f0"].astype(np.float32), R_F0, n)
    pd = _pool(x["pd"].astype(np.float32), R_F0, n)
    f0 = np.log1p(f0)
    feat = np.concatenate([ppg, vec, f0[:, None], pd[:, None], mel], axis=1)
    return feat.astype(np.float32)


def _pad_or_trim_1d(x: np.ndarray, n: int) -> np.ndarray:
    x = np.asarray(x)
    if x.shape[0] > n:
        return x[:n]
    if x.shape[0] < n:
        pad = np.repeat(x[-1:], n - x.shape[0]) if x.shape[0] else np.zeros(n, dtype=x.dtype)
        return np.concatenate([x, pad])
    return x


def f0_to_bins(f0_100: np.ndarray, pd_100: np.ndarray, n: int) -> np.ndarray:
    """把 ori 的 100Hz f0/pd 离散化到 25Hz 网格的 f0 bin (n,) int64。

    每个 25Hz 帧 = 4 个 100Hz 帧: 若其中任一是 voiced(pd>PD_THR 且 f0 在
    [F0_MIN,F0_MAX]), 取 voiced 帧 f0 的中位数做 log2 均匀量化 -> 1..N_F0_BINS;
    否则判 unvoiced -> 0。crepe 对静音输出 sentinel f0≈991 + pd≈0.003, 靠 pd 门排除。
    """
    target = n * R_F0
    f0 = _pad_or_trim_1d(np.asarray(f0_100, np.float32), target).reshape(n, R_F0)
    pd = _pad_or_trim_1d(np.asarray(pd_100, np.float32), target).reshape(n, R_F0)
    voiced = (pd > PD_THR) & (f0 >= F0_MIN) & (f0 <= F0_MAX)
    lo = float(np.log2(F0_MIN))
    hi = float(np.log2(F0_MAX))
    bins = np.zeros(n, dtype=np.int64)
    for i in range(n):
        if not voiced[i].any():
            bins[i] = 0
            continue
        f = float(np.median(f0[i][voiced[i]]))
        u = (float(np.log2(f)) - lo) / (hi - lo)
        bins[i] = 1 + int(np.clip(u * N_F0_BINS, 0.0, float(N_F0_BINS - 1)))
    return bins


def load_npz(cache_dir: Path, dataset: str, sid: str) -> dict:
    with np.load(cache_dir / dataset / f"{sid}.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files if k != "meta"}


# ---- 按窗读: 只取需要的行, 不整条读 ----
# 缓存里每首歌存的是整曲原始特征(中位 225s), 而训练只用其中 750 帧(30s)。整条读的
# 话每条 ~122MB, 7 卡每步要读 82GB, 而盘只有 ~3.7GB/s -> 每步 22s 全花在等磁盘上,
# GPU 只忙 18%。np.savez 写的 entry 是未压缩的(STORED), 所以 zip entry 支持 seek:
# 给出需要的行区间就能只读这段字节, 把每样本 122MB 降到 ~12MB。

_NPY_MAGIC = b"\x93NUMPY"


def _read_npy_header(f):
    """读 .npy 头, 返回 (dtype, shape, fortran_order, 数据起始偏移)。"""
    if f.read(6) != _NPY_MAGIC:
        raise ValueError("不是 .npy 数据")
    ver = f.read(2)
    if ver[0] == 1:
        hlen, hdr = struct.unpack("<H", f.read(2))[0], 10
    else:
        hlen, hdr = struct.unpack("<I", f.read(4))[0], 12
    meta = ast.literal_eval(f.read(hlen).decode("latin1"))
    return np.dtype(meta["descr"]), tuple(meta["shape"]), bool(meta["fortran_order"]), hdr + hlen


def _array_from_bytes(buf: bytes) -> np.ndarray:
    """把一段含头的 .npy 字节解析成 ndarray(只读视图, 不拷贝)。"""
    dt, shape, fortran, off = _read_npy_header(io.BytesIO(buf))
    a = np.frombuffer(buf, dtype=dt, offset=off)
    return a.reshape(shape[::-1]).T if fortran else a.reshape(shape)


class NpzReader:
    """按「行窗口」读 npz 里的 C 连续数组, 不整条读。

    要求 zip entry 未压缩(缓存是 np.savez 写的, 抽查 60 首全是 STORED); 压缩过就整条读
    再切片, 结果不变只是慢。C 序数组一次读完所需的行; F 序(mel 是)按列读, 每列内部连续。
    用法: `with NpzReader(path) as z: z.window("ppg", 1000, 2500)`。
    """

    def __init__(self, path):
        self.path = Path(path)
        self.zf = zipfile.ZipFile(self.path, "r")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.zf.close()

    def _entry(self, name: str) -> str:
        """npz 里 entry 名带 .npy 后缀, 对外统一用裸 key(ppg/rvq_codes)。"""
        return name if name.endswith(".npy") else f"{name}.npy"

    def has(self, name: str) -> bool:
        return self._entry(name) in self.zf.namelist()

    def read(self, name: str) -> np.ndarray:
        """整条读(只给 rvq_codes / f0 / pd 这类小数组用)。"""
        return _array_from_bytes(self.zf.read(self._entry(name)))

    def shape(self, name: str) -> tuple:
        """只解头拿 shape, 不读数据。"""
        with self.zf.open(self._entry(name)) as f:
            return _read_npy_header(f)[1]

    def window(self, name: str, r0: int, r1: int) -> np.ndarray:
        """只读行区间 [r0, r1)(超出部分自动夹到 [0, nrow])。"""
        info = self.zf.getinfo(self._entry(name))
        if info.compress_type != zipfile.ZIP_STORED:
            return self.read(name)[r0:r1]
        with self.zf.open(self._entry(name)) as f:
            dt, shape, fortran, off = _read_npy_header(f)
            if len(shape) == 0:
                return self.read(name)[r0:r1]
            nrow = int(shape[0])
            r0 = max(0, min(int(r0), nrow))
            r1 = max(r0, min(int(r1), nrow))
            if not fortran:
                # C 序: 需要的行是一段连续字节, 一次读完
                inner = int(np.prod(shape[1:], dtype=np.int64))
                row = inner * dt.itemsize
                f.seek(off + r0 * row)
                buf = f.read((r1 - r0) * row)
                if len(buf) != (r1 - r0) * row:
                    raise IOError(f"{self.path.name}:{name} 短读 {len(buf)}/{(r1 - r0) * row}")
                return np.frombuffer(buf, dtype=dt, count=(r1 - r0) * inner).reshape(
                    (r1 - r0,) + shape[1:])
            # F 序(缓存里的 mel 就是): 内存按列排, 每列内部连续, 所以逐列读 [r0,r1)
            ncol = int(np.prod(shape[1:], dtype=np.int64))
            col = nrow * dt.itemsize
            nb = (r1 - r0) * dt.itemsize
            out = np.empty((nrow, ncol), dtype=dt, order="F")
            for j in range(ncol):
                f.seek(off + j * col + r0 * dt.itemsize)
                buf = f.read(nb)
                if len(buf) != nb:
                    raise IOError(f"{self.path.name}:{name} 第{j}列短读 {len(buf)}/{nb}")
                out[r0:r1, j] = np.frombuffer(buf, dtype=dt)
            return out[r0:r1].reshape((r1 - r0,) + shape[1:])

    def asdict(self) -> dict:
        """整条读全部 key(除 meta), 与 load_npz 返回一致。"""
        return {n[:-4]: self.read(n) for n in self.zf.namelist()
                if n.endswith(".npy") and n != "meta.npy"}


def _feat_window(z: NpzReader, start25: int, c: int,
                 fused_ppg: bool = False, fused_mel: bool = False) -> np.ndarray:
    """只读窗口 [start25, start25+c) 这 c 个 25Hz 帧所需的原始行, 池化成 (c, FEAT_DIM)。

    等价于 build_feature(x, T)[start:start+c]: _pool 永远取传入数组的前 n*r 行, 而
    「先切窗再池化」得到的就是同一批帧(每帧只由自己那 r 行决定), 但磁盘上只碰这一窗。
    网格逐数组判断: 原生率缓存 ppg/vec 行数 ≈ 2*T_route、mel ≈ 4*T_route; 融合缓存
    (ext, --grid model25)里 ppg/vec ≈ T_route、mel ≈ T_route。f0/pd 永远 100Hz。
    fused 标志由调用方用 shape("ppg")[0] < 2*T_route 判定(必须用全长比, 窗口内比会误判)。
    """
    a0, a1 = (start25, start25 + c) if fused_ppg else \
        (start25 * R_FEAT, (start25 + c) * R_FEAT)
    b0, b1 = start25 * R_F0, (start25 + c) * R_F0
    m0, m1 = (start25, start25 + c) if fused_mel else \
        (start25 * R_MEL, (start25 + c) * R_MEL)
    ppg = _pool(np.asarray(z.window("ppg", a0, a1), dtype=np.float32),
                1 if fused_ppg else R_FEAT, c)
    vec = _pool(np.asarray(z.window("vec", a0, a1), dtype=np.float32),
                1 if fused_ppg else R_FEAT, c)
    f0 = _pool(np.asarray(z.window("f0", b0, b1), dtype=np.float32), R_F0, c)
    pd = _pool(np.asarray(z.window("pd", b0, b1), dtype=np.float32), R_F0, c)
    mel = _pool(np.asarray(z.window("mel", m0, m1), dtype=np.float32),
                1 if fused_mel else R_MEL, c)
    f0 = np.log1p(f0)
    return np.concatenate([ppg, vec, f0[:, None], pd[:, None], mel], axis=1).astype(np.float32)


def _f0_window(z: NpzReader, start25: int, c: int) -> np.ndarray:
    """窗口版的 f0_to_bins: 只读 4c 行 f0/pd。"""
    b0, b1 = start25 * R_F0, (start25 + c) * R_F0
    return f0_to_bins(z.window("f0", b0, b1), z.window("pd", b0, b1), c)


class RvqAlignDataset(Dataset):
    """一次返回一个 25Hz 窗: feat_ts/feat_ot + codes_ts/ot/ori + f0_bins 目标。"""

    def __init__(self, ids, cache_dir, chunk_frames, is_train=True, seed=0,
                 ot_route="outtune", ts_route="timeshift"):
        self.ids = list(ids)
        self.cache_dir = Path(cache_dir)
        self.chunk_frames = chunk_frames      # 30s * 25Hz = 750
        self.is_train = is_train
        self.seed = seed
        # ts 槽(音准来源)与 ot 槽(节奏/参考输入)的数据来源目录名都可切:
        #   ot_route = "outtune_noise" -> 用"跑调+加噪"做节奏/参考输入
        #   ts_route = "timeshift_svc" -> ts 槽 = 时间偏移+换音色(逼模型从 ot 槽取音色)
        self.ot_route = ot_route
        self.ts_route = ts_route

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        sid = self.ids[idx]
        C = self.chunk_frames
        with NpzReader(self.cache_dir / self.ts_route / f"{sid}.npz") as zts, \
                NpzReader(self.cache_dir / self.ot_route / f"{sid}.npz") as zot, \
                NpzReader(self.cache_dir / "ori" / f"{sid}.npz") as zori:
            for z, nm in ((zts, self.ts_route), (zot, self.ot_route), (zori, "ori")):
                if not z.has("rvq_codes"):
                    raise RuntimeError(f"缓存缺少 rvq_codes({sid}/{nm}), 需先跑 encode_rvq_codes")

            # rvq_codes 只有 ~0.2MB, 整条读; 顺便用它定全曲帧数 T
            codes_ts = np.asarray(zts.read("rvq_codes")).T.astype(np.int64)     # (T, Q)
            codes_ot = np.asarray(zot.read("rvq_codes")).T.astype(np.int64)
            codes_ori = np.asarray(zori.read("rvq_codes")).T.astype(np.int64)
            # 三路同源(都由 ori 派生), 时长应一致; 取最小帧数对齐
            T = min(codes_ts.shape[0], codes_ot.shape[0], codes_ori.shape[0])

            # 网格识别(见 _feat_window docstring): 用「数组全长 vs 路线时长」比, 不能用窗口内
            # 行数比(末尾窗会误判)。ppg 全长 < 2*T(50Hz 应有行数) => 已融合到 25Hz。
            ts_fused = zts.shape("ppg")[0] < 2 * codes_ts.shape[0]
            ot_fused = zot.shape("ppg")[0] < 2 * codes_ot.shape[0]
            ts_mel_fused = zts.shape("mel")[0] < 4 * codes_ts.shape[0]
            ot_mel_fused = zot.shape("mel")[0] < 4 * codes_ot.shape[0]

            if T >= C:
                # 快路径: 先定窗口, 再只读这 C 帧需要的原始行(每样本 ~122MB -> ~12MB)
                if self.is_train:
                    start = int(torch.randint(0, T - C + 1, (1,)).item())
                else:
                    start = (self.seed + idx) % (T - C + 1)
                feat_ts = _feat_window(zts, start, C, ts_fused, ts_mel_fused)
                feat_ot = _feat_window(zot, start, C, ot_fused, ot_mel_fused)
                f0_bins = _f0_window(zori, start, C)                       # (C,) @25Hz
                codes_ts = codes_ts[start:start + C]
                codes_ot = codes_ot[start:start + C]
                codes_ori = codes_ori[start:start + C]
                mask = np.zeros(C, dtype=bool)
            else:
                # 不足一个 chunk 的短歌: 数据量本来就小, 整读后按旧语义把尾巴补零
                feat_ts = build_feature(zts.asdict(), T)
                feat_ot = build_feature(zot.asdict(), T)
                f0_bins = f0_to_bins(zori.read("f0"), zori.read("pd"), T)
                codes_ts = codes_ts[:T]
                codes_ot = codes_ot[:T]
                codes_ori = codes_ori[:T]
                mask = np.zeros(C, dtype=bool)
                mask[T:] = True

        def _pad(a):
            out = np.zeros((C,) + a.shape[1:], dtype=a.dtype)
            out[: a.shape[0]] = a
            return out

        return {
            "feat_ts": torch.from_numpy(_pad(feat_ts)),
            "feat_ot": torch.from_numpy(_pad(feat_ot)),
            "codes_ts": torch.from_numpy(_pad(codes_ts)),
            "codes_ot": torch.from_numpy(_pad(codes_ot)),
            "codes_ori": torch.from_numpy(_pad(codes_ori)),
            "f0_bins_ori": torch.from_numpy(_pad(f0_bins)),
            "mask": torch.from_numpy(mask),
        }


def collate(batch):
    out = {}
    for k in batch[0]:
        out[k] = torch.stack([b[k] for b in batch], dim=0)
    return out


def load_ids(id_list_path: Path, val_fraction: float, seed: int):
    ids = [ln.strip() for ln in open(id_list_path, encoding="utf-8")
           if ln.strip() and not ln.startswith("#")]
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    n_val = max(1, int(len(ids) * val_fraction))
    return ids[n_val:], ids[:n_val]


if __name__ == "__main__":
    import sys
    cache = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
        str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/data/cache")
    ids = [ln.strip() for ln in open(cache / "ids_complete.txt") if ln.strip()][:2]
    ds = RvqAlignDataset(ids, cache, chunk_frames=750, is_train=True)
    s = ds[0]
    for k, v in s.items():
        print(k, tuple(v.shape), v.dtype)
