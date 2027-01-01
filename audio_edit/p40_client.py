#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p40 对齐服务客户端: 产出像 197644.p40_full_svc.wav 这样的对齐修正音频。

服务端: mei_p40_server 上 align_server.py (:18000), 常驻部署(见 P40_DEPLOY.md)。
口径: user(跑调/节奏源, ot 槽) + ref(音准源, ts 槽), svc=True 时参考先换成用户音色,
输出 48k 立体声 wav, 全曲不截断(max_seconds=0)。

用法(p40 上):
  python p40_client.py --user A.m4a --ref B.m4a --out OUT.wav
  python p40_client.py --user A.m4a --ref B.m4a --out OUT.wav --max-seconds 20
  python p40_client.py --user A.m4a --ref B.m4a --out OUT.wav --no-svc
若 --user/--ref 已经是 p40 服务器上的文件(如 /data/nfs/...), 加 --server-paths 免上传。
从别的机器调: --host <p40-ip>。
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
import time
import urllib.request
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--user", required=True, help="跑调/节奏源音频 -> ot 槽")
    ap.add_argument("--ref", required=True, help="音准源音频 -> ts 槽(svc 时先转音色)")
    ap.add_argument("--out", required=True, help="输出 wav 路径(本地)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18000)
    ap.add_argument("--no-svc", action="store_true", help="参考不做 SVC, 直接入 ts 槽")
    ap.add_argument("--max-seconds", type=float, default=0.0, help=">0 只处理前 N 秒; 0=整首")
    ap.add_argument("--start-sec", type=float, default=0.0)
    ap.add_argument("--server-paths", action="store_true",
                    help="--user/--ref 视为 p40 服务器上的路径, 不做 base64 上传")
    a = ap.parse_args()

    body = {"svc": not a.no_svc, "max_seconds": a.max_seconds, "start_sec": a.start_sec}
    if a.server_paths:
        body["user_audio_path"], body["ref_audio_path"] = a.user, a.ref
    else:
        for k, p in (("user", a.user), ("ref", a.ref)):
            f = Path(p)
            if not f.is_file():
                sys.exit(f"本地文件不存在: {p}   (若是服务器路径请加 --server-paths)")
            body[f"{k}_audio_base64"] = base64.b64encode(f.read_bytes()).decode()
            body[f"{k}_audio_ext"] = f.suffix.lstrip(".") or "wav"

    url = f"http://{a.host}:{a.port}/align"
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    print(f"POST {url}  svc={not a.no_svc} max={a.max_seconds}s start={a.start_sec}s",
          flush=True)
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=7200) as r:
        d = json.loads(r.read().decode())
    print(f"HTTP 200 耗时 {time.time() - t0:.1f}s")
    b64 = d.pop("audio_base64", "")
    print(json.dumps(d, ensure_ascii=False))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(base64.b64decode(b64))
    print(f"已写 {out}  ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
