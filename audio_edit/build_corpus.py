#!/usr/bin/env python3
# build_corpus.py — batch12 全量 10.5k 首切音符 -> jsonl 语料（train + holdout）
# 用法: python build_corpus.py <ids_file> <out_dir> [n_workers]
import numpy as np, json, sys, os, hashlib
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from note_split import notes_from_song

ROOT = "/data/nfs/xiaoyu/audio_edit/pitch_dit_data/batch12"
HOLDOUT_MOD = 21  # hash%21==0 -> holdout (~505 首)

def proc(sid):
    d = os.path.join(ROOT, sid)
    try:
        f0 = np.load(os.path.join(d, "f0.npy"))
        conf = np.load(os.path.join(d, "conf.npy"))
        notes = notes_from_song(f0, conf)
    except Exception as e:
        return {"id": sid, "error": str(e)}
    return {"id": sid, "notes": notes}

def main():
    ids_file, out_dir = sys.argv[1], sys.argv[2]
    n_workers = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    os.makedirs(out_dir, exist_ok=True)
    ids = [l.strip() for l in open(ids_file) if l.strip()]
    n_train = n_hold = n_err = n_empty = 0
    ft = open(os.path.join(out_dir, "corpus_train.jsonl"), "w")
    fh = open(os.path.join(out_dir, "corpus_holdout.jsonl"), "w")
    with Pool(n_workers) as pool:
        for i, rec in enumerate(pool.imap_unordered(proc, ids, chunksize=16)):
            if "error" in rec:
                n_err += 1
                continue
            if len(rec["notes"]) < 8:
                n_empty += 1
                continue
            h = int(hashlib.md5(rec["id"].encode()).hexdigest(), 16)
            if h % HOLDOUT_MOD == 0:
                fh.write(json.dumps(rec) + "\n"); n_hold += 1
            else:
                ft.write(json.dumps(rec) + "\n"); n_train += 1
            if (i + 1) % 1000 == 0:
                print(f"progress {i+1}/{len(ids)} train={n_train} hold={n_hold} err={n_err} empty={n_empty}", flush=True)
    ft.close(); fh.close()
    print(f"DONE train={n_train} holdout={n_hold} err={n_err} empty={n_empty}", flush=True)

if __name__ == "__main__":
    main()
