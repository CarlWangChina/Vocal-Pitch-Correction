#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p40 服务端到端测试: 两条真实请求(path 输入 + base64 输入)。

用法(p40 上): python test_p40_api.py [port]
"""
import base64
import json
import sys
import time
import urllib.request

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 18000
BASE = f"http://127.0.0.1:{PORT}"
ROOT = "/data/nfs/xiaoyu/audio_edit"


def post(path, body, timeout=900):
    data = json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data=data,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode()), time.time() - t0


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=30) as r:
        return json.loads(r.read().decode())


print("=== /health ===")
h = get("/health")
print(f"  ok={h['ok']} ckpt_step={h['ckpt_step']} busy={h['busy_gpus']}")

print("\n=== 请求 1: path 输入, 20s, 带 SVC ===")
s, r, el = post("/align", {
    "user_audio_path": f"{ROOT}/test_audio/197644.outtune_timeshift.m4a",
    "ref_audio_path": f"{ROOT}/test_audio/197644.orig.m4a",
    "max_seconds": 20, "svc": True,
})
b64 = r.pop("audio_base64", "")
print(f"  HTTP {s}  耗时 {el:.1f}s")
print(f"  {json.dumps({k: v for k, v in r.items() if k != 'audio_base64'}, ensure_ascii=False)}")
print(f"  音频 base64 长度 {len(b64)} 字节 -> 约 {len(b64)*3/4/1024/1024:.2f} MB")
out1 = "/tmp/api_out1.wav"
with open(out1, "wb") as f:
    f.write(base64.b64decode(b64))
print(f"  已写 {out1}")

print("\n=== 请求 2: base64 输入, 10s, 不带 SVC ===")
with open(f"{ROOT}/test_audio/197644.outtune_timeshift.m4a", "rb") as f:
    ub = base64.b64encode(f.read()).decode()
with open(f"{ROOT}/test_audio/197644.orig.m4a", "rb") as f:
    rb = base64.b64encode(f.read()).decode()
s, r, el = post("/align", {
    "user_audio_base64": ub, "user_audio_ext": "m4a",
    "ref_audio_base64": rb, "ref_audio_ext": "m4a",
    "max_seconds": 10, "svc": False,
})
b64 = r.pop("audio_base64", "")
print(f"  HTTP {s}  耗时 {el:.1f}s (上传 {len(ub)/1024/1024:.1f} MB base64)")
print(f"  {json.dumps({k: v for k, v in r.items() if k != 'audio_base64'}, ensure_ascii=False)}")
out2 = "/tmp/api_out2.wav"
with open(out2, "wb") as f:
    f.write(base64.b64decode(b64))
print(f"  已写 {out2}")

print("\n=== 请求 3: 缺字段(应 400) ===")
try:
    post("/align", {"user_audio_path": "/nope.wav"})
except urllib.error.HTTPError as e:
    print(f"  HTTP {e.code}: {e.read().decode()[:120]}")

print("\n=== 请求 4: 文件不存在(应 500) ===")
try:
    s, r, el = post("/align", {"user_audio_path": "/nope.wav",
                               "ref_audio_path": "/nope2.wav"})
    print(f"  HTTP {s}: {r.get('error', '')[:100]}")
except urllib.error.HTTPError as e:
    print(f"  HTTP {e.code}: {e.read().decode()[:120]}")

print("\n完成")
