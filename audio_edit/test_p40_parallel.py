#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""并发测试: 4 条请求同时打, 验证是否分发到不同 GPU。"""
import base64
import json
import threading
import time
import urllib.request

PORT = 18000
BASE = f"http://127.0.0.1:{PORT}"
ROOT = "/data/nfs/xiaoyu/audio_edit"
N = 4

res = {}


def worker(i):
    t0 = time.time()
    body = {
        "user_audio_path": f"{ROOT}/test_audio/197644.outtune_timeshift.m4a",
        "ref_audio_path": f"{ROOT}/test_audio/197644.orig.m4a",
        "max_seconds": 8, "svc": False,
    }
    req = urllib.request.Request(BASE + "/align", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            d = json.loads(r.read().decode())
        res[i] = ("OK", round(time.time() - t0, 1), d.get("T_frames"))
    except Exception as e:
        res[i] = ("ERR", str(e)[:80], None)


def peek_busy():
    with urllib.request.urlopen(BASE + "/health", timeout=30) as r:
        return json.loads(r.read().decode())["busy_gpus"]


ts = [threading.Thread(target=worker, args=(i,)) for i in range(N)]
t0 = time.time()
for t in ts:
    t.start()
time.sleep(6)
print(f"启动 {N} 条并发后 busy_gpus={peek_busy()}")
time.sleep(4)
print(f"再 4s 后 busy_gpus={peek_busy()}")
for t in ts:
    t.join()
print(f"\n总耗时 {time.time()-t0:.1f}s")
for i in sorted(res):
    print(f"  请求{i}: {res[i]}")
print("\n串行单条约 36s; 若总耗时远小于 4*36=144s 说明真的并行")
