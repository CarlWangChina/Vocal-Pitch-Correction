"""方案 A 评测: 在 audio_test_11 的 22 条音轨上比对
   crepe / crepe+periodicity门限 / rmvpe / hybrid(crepe+rmvpe/pyin 投票)
的八度一致性、稳定度与切换比例。

每个 worker 只处理分配给自己的文件, 输出 JSONL 一行一文件。
用法: CUDA_VISIBLE_DEVICES=N python eval_hybrid.py <file_list> <out.jsonl>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/data/code/PythonProjects/pitchfix/weight_init")
import hybrid_f0 as hy  # noqa: E402


def stats(f0, name):
    """voiced 帧的稳定性: 相邻帧半音跳变 >6 的比例(粗糙八度抖动指标)。"""
    v = f0 > 0
    if v.sum() < 10:
        return {"name": name, "voiced": int(v.sum())}
    idx = np.where(v)[0]
    seq = f0[idx]
    step = 12 * np.log2(seq[1:] / np.maximum(seq[:-1], 1e-6))
    return {
        "name": name,
        "voiced": int(v.sum()),
        "median_hz": round(float(np.median(seq)), 1),
        "jump_gt6st": round(float((np.abs(step) > 6).mean()), 4),
        "jump_gt10st": round(float((np.abs(step) > 10).mean()), 4),
    }


def oct_disagree(a, b, tol_st=3.0):
    """a/b 相差整数个八度(残差<=tol)的 voiced 帧占比 + 方向分布。"""
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    m = (a > 0) & (b > 0)
    if m.sum() < 50:
        return None, 0, 0
    d = 12 * np.log2(a[m] / b[m])
    k = np.rint(d / 12.0)
    bad = (np.abs(d - 12 * k) <= tol_st) & (np.abs(k) >= 1)
    return round(float(bad.mean()), 4), int(bad.sum()), int(m.sum())


def main(list_path, out_path, do_pyin):
    files = [l.strip() for l in Path(list_path).read_text().splitlines() if l.strip()]
    with open(out_path, "a") as fo:
        for f in files:
            try:
                r = hy.extract(f, device="cuda", do_pyin=do_pyin, require_pyin=do_pyin)
                f_cr = r["crepe_raw"]
                f_gated = r["crepe"]
                f_rm = r["rmvpe"]
                f_py = r["pyin"]
                f_hy = r["f0"]
                row = {
                    "file": Path(f).name,
                    "dir": str(Path(f).parent),
                    "dur": round(len(f_cr) / 100.0, 1),
                    "crepe": stats(f_cr, "crepe"),
                    "crepe_gated": stats(f_gated, "crepe_gated"),
                    "rmvpe": stats(f_rm, "rmvpe"),
                    "hybrid": stats(f_hy, "hybrid"),
                    "switched_ratio": round(r["switched_ratio"], 4),
                    "switched_frames": r["switched_frames"],
                    "voiced_frames": r["voiced_frames"],
                    "periodicity_below_0.5": round(float((r["periodicity"] < 0.5).mean()), 4),
                }
                d_cr_rm, nbad, ntot = oct_disagree(f_cr, f_rm)
                row["crepe_vs_rmvpe_oct_disagree"] = d_cr_rm
                d_cr_py, _, _ = oct_disagree(f_cr, f_py) if f_py is not None else (None, 0, 0)
                row["crepe_vs_pyin_oct_disagree"] = d_cr_py
                d_hy_py, _, _ = oct_disagree(f_hy, f_py) if f_py is not None else (None, 0, 0)
                row["hybrid_vs_pyin_oct_disagree"] = d_hy_py
                d_rm_py, _, _ = oct_disagree(f_rm, f_py) if f_py is not None else (None, 0, 0)
                row["rmvpe_vs_pyin_oct_disagree"] = d_rm_py
                fo.write(json.dumps(row, ensure_ascii=False) + "\n")
                fo.flush()
                print("OK", row["file"], row["switched_ratio"], flush=True)
            except Exception as e:  # noqa: BLE001
                fo.write(json.dumps({"file": Path(f).name, "error": repr(e)}, ensure_ascii=False) + "\n")
                fo.flush()
                print("ERR", f, repr(e), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] == "1" if len(sys.argv) > 3 else False)
