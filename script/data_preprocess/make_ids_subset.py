#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从 old 全量 id 里随机抽子集写回 ids.txt(训练用)。

原因(实测): 整曲 cache 每首每路 ~42MB(mel 存 float16 后), 两路(ts_svc + outtune)
× 23875 首 ≈ 2.0TB, 而 cache 盘(nvme1n1) 只剩 1.7TB。本项目 phase3 同样原因用过
15894 子集(run_encode_noise.sh 注释: "默认 ids.txt 有 23875 个, 会多建一倍数据
(~1.1T)且磁盘放不下")。

抽样口径: random.Random(0).sample -> 可复现, 与 id 排序无关。全量清单另存
ids_all_old.txt, 以后腾出空间可按它扩回。

用法: python make_ids_subset.py [N]
"""
import random
import shutil
import sys
from pathlib import Path

CACHE = Path("/mnt/nvme1n1/audio_edit/cache")


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 17000
    cur = CACHE / "ids.txt"
    ids = [ln.strip() for ln in cur.read_text(encoding="utf-8").splitlines() if ln.strip()]

    allp = CACHE / "ids_all_old.txt"
    if not allp.exists():
        shutil.copy(cur, allp)
        print("全量清单存档 ->", allp)
    full = [ln.strip() for ln in allp.read_text(encoding="utf-8").splitlines() if ln.strip()]

    if n >= len(full):
        sub = full
    else:
        sub = sorted(random.Random(0).sample(full, n))
    cur.write_text("\n".join(sub) + "\n", encoding="utf-8")
    print(f"ids.txt: {len(ids)} -> {len(sub)}  (全量存档 {len(full)})")
    print("样例:", sub[:3])


if __name__ == "__main__":
    main()
