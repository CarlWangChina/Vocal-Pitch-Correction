#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成"被测 id -> 随机音色参考"映射(md5 id 版)。

与 make_spk_map_old.py 同口径, 只把 id 来源参数化:
  - 池 = data/spk16k(14143 个 30s 片段, 来自 audio_ori_old 的中间 30s 有声片段)。
  - px32k 那批 id 是 m4a 内容的 md5, **天然不会出现在池里**, 所以全部走
    "从池里随机选一个" 这一支 —— 也就是用户要的"音色随机替换"。
  - 随机数按 sha1(id) 播种: 可复现, 与分片/顺序无关, 重跑同一条 id 得到同一音色。

用法:
  python make_spk_map_ext.py --ids /mnt/nvme1n1/audio_edit/data/px32k_ids.txt \
      --out /mnt/nvme0n1p1/audio_edit/data/timeshift_svc_spk_map_ext.tsv
"""
import argparse
import hashlib
import random
from pathlib import Path


def seed(s):
    return int.from_bytes(hashlib.sha1(s.encode()).digest()[:8], "big")


def main():
    ap = argparse.ArgumentParser(description="生成 md5 id -> 随机音色参考 映射")
    ap.add_argument("--ids", required=True, help="每行一个被测 id")
    ap.add_argument("--spk-dir", default="/mnt/nvme0n1p1/audio_edit/data/spk16k")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ids = [l.strip() for l in open(args.ids, encoding="utf-8") if l.strip()]
    pool = sorted(p.stem for p in Path(args.spk_dir).glob("*.wav"))
    assert pool, f"{args.spk_dir} 里没有片段"
    print(f"ids {len(ids)}, 片段池 {len(pool)} 首")

    pool_set = set(pool)
    rows = []
    n_self = 0
    for sid in ids:
        rng = random.Random(seed(sid))
        if sid in pool_set:
            # 自己也有片段 -> 排除自己重摇(不许用自己的音色)
            j = rng.randrange(len(pool))
            while pool[j] == sid:
                j = rng.randrange(len(pool))
            ref = pool[j]
            n_self += 1
        else:
            ref = pool[rng.randrange(len(pool))]
        rows.append((sid, ref))

    with open(args.out, "w", encoding="utf-8") as f:
        f.write("# 被测id\t参考音色来源(片段在 spk16k/, 源音频在 audio_ori_old)\t片段\n")
        for a, b in rows:
            f.write(f"{a}\t{b}\t{b}.wav\n")

    used = {b for _, b in rows}
    print(f"写入 {args.out}: {len(rows)} 行, 覆盖参考 {len(used)} 首, 自身在池中 {n_self} 个")
    miss = [b for _, b in rows if not (Path(args.spk_dir) / f"{b}.wav").exists()]
    print(f"指向缺失片段: {len(miss)}")


if __name__ == "__main__":
    main()
