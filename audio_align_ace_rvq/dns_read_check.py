#!/usr/bin/env python
"""读 DNS-Noise 的 parquet：验证 pyarrow 可用 + 看 schema + 真解码一条 FLAC。
用法: python dns_read_check.py [split] [n_files]
"""
import os
import io, sys, glob, os
import pyarrow.parquet as pq
import soundfile as sf

ROOT = str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/data/DNS-Noise"
split = sys.argv[1] if len(sys.argv) > 1 else "noise"
n_files = int(sys.argv[2]) if len(sys.argv) > 2 else 1

files = sorted(glob.glob(os.path.join(ROOT, split, "*.parquet")))
print(f"split={split}  文件数={len(files)}  大小={sum(os.path.getsize(f) for f in files)/2**30:.2f} GiB")

f0 = files[0]
pf = pq.ParquetFile(f0)
print(f"\n首文件 {os.path.basename(f0)}  rows={pf.metadata.num_rows}  row_groups={pf.metadata.num_row_groups}")
print("schema:")
print(pf.schema_arrow)

tot = 0
for f in files[:n_files]:
    tot += pq.ParquetFile(f).metadata.num_rows
print(f"\n前 {n_files} 个文件合计 rows={tot}")

tbl = pq.read_table(f0, columns=["audio", "duration", "sample_rate", "source_file"])
row = tbl.slice(0, 1).to_pylist()[0]
a = row["audio"]
print(f"\n第一条: source_file={row['source_file']!r} duration={row['duration']:.3f}s sr={row['sample_rate']}")
print(f"  audio 字段类型={type(a).__name__} bytes={len(a['bytes'])} path={a['path']!r}")
print(f"  前 4 字节={a['bytes'][:4]!r}  (b'fLaC' = FLAC)")
wav, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32", always_2d=True)
print(f"  sf.read -> shape={wav.shape} sr={sr} peak={abs(wav).max():.4f} rms={(wav**2).mean()**0.5:.4f}")
print("\nOK: pyarrow 可读 parquet，soundfile 可解 FLAC。")
