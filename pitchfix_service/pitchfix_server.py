#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""pitchfix 修音服务端: 纯 stdlib HTTP, 包装 run_pitchfix_job.py。

端点(与 align_service 对齐):
  GET  /health                -> {"ok": true, "gpu": ..., "queue": ...}
  GET  /                      -> 网页(web/index.html)
  GET  /demo/peaks.json       -> demo 波形峰值
  GET  /demo/<name>.m4a       -> demo 音频(支持 Range)
  POST /up/init|/up/chunk|/up/finish   分块上传(隧道场景必用)
  POST /submit2               -> JSON 提交(upload ids + opts{gate,denoise,multispk,tempo}), 入队返回 job
  GET  /job/<id>              -> {"state":"queued|running|done|failed", "stage": ...}
  GET  /status                -> {"running":[...], "queued":N}
  GET  /audio/<id>            -> 结果 wav (?download=1 附件)

任务队列: 单 worker 固定 GPU(默认 2 号卡), 子进程逐阶段执行,
stdout 的 "[stage] xxx" 行实时刷新 job.stage。
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import queue
import re
import shutil
import subprocess
import threading
import time
import uuid
from collections import OrderedDict
from email.parser import BytesParser
from email.policy import default as email_default
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WEIGHT = Path(os.environ.get("PITCHFIX_ROOT",
                             "/data/code/PythonProjects/pitchfix")) / "weight_init"
LOG = logging.getLogger("pitchfix_server")

WEB_DIR = ROOT / "web"
IO_ROOT = Path(os.environ.get("PITCHFIX_IO_ROOT",
                             "/data/code/PythonProjects/pitchfix_svc_io"))
WEB_IO = IO_ROOT / "web"
JOB_TTL_S = 24 * 3600
UP_CHUNK = 512 * 1024

GPU = 2
_PY = "/home/xiaoyu/anaconda3/envs/diffpitcher/bin/python"

_jobs = OrderedDict()           # jid -> Job
_queue = queue.Queue()
# RLock: Job.snapshot() -> _queue_position() 会在持锁期间再次取锁,
# 用普通 Lock 会在 /status 里自锁, 服务整体卡死(无法响应任何请求)。
_q_lock = threading.RLock()

_UP = {}
_UP_LOCK = threading.Lock()


def _gc_jobs():
    while True:
        time.sleep(600)
        now = time.time()
        with _q_lock:
            for jid in list(_jobs.keys()):
                j = _jobs[jid]
                if now - j.t0 > JOB_TTL_S:
                    del _jobs[jid]


class Job:
    def __init__(self, jid, workdir, gate, user_name, ref_name, denoise=True,
                 multispk=False, tempo=False, octave=False, f0_hybrid=False,
                 backend="samoye"):
        self.id = jid
        self.workdir = Path(workdir)
        self.gate = bool(gate)
        self.denoise = bool(denoise)
        self.multispk = bool(multispk)
        self.tempo = bool(tempo)
        self.octave = bool(octave)
        self.f0_hybrid = bool(f0_hybrid)
        self.backend = "sifigan" if backend == "sifigan" else "samoye"
        self.f0_hybrid_frames = 0
        self.octave_applied = False
        self.octave_shift_st = 0
        self.user_name = user_name
        self.ref_name = ref_name
        self.state = "queued"
        self.stage = "queued"
        self.error = None
        self.out_path = None
        self.t0 = time.time()
        self.t_start = None
        self.duration_s = None

    def snapshot(self):
        return {"job": self.id, "state": self.state, "stage": self.stage,
                "gate": self.gate, "multispk": self.multispk,
                "tempo": self.tempo, "octave": self.octave,
                "f0_hybrid": self.f0_hybrid,
                "backend": self.backend,
                "f0_hybrid_frames": self.f0_hybrid_frames,
                "octave_applied": self.octave_applied,
                "octave_shift_st": self.octave_shift_st,
                "error": self.error,
                "position": _queue_position(self.id),
                "duration_s": self.duration_s,
                "user_name": self.user_name}


def _queue_position(jid):
    with _q_lock:
        try:
            items = list(_queue.queue)
        except Exception:
            return 0
    for i, j in enumerate(items):
        if j.id == jid:
            return i + 1
    return 0


def submit_job(jid, workdir, gate, user_name, ref_name, denoise=True,
               multispk=False, tempo=False, octave=False, f0_hybrid=False,
               backend="samoye"):
    job = Job(jid, workdir, gate, user_name, ref_name, denoise=denoise,
              multispk=multispk, tempo=tempo, octave=octave,
              f0_hybrid=f0_hybrid, backend=backend)
    with _q_lock:
        _jobs[jid] = job
        _queue.put(job)
    return job, _queue.qsize() - 1


def _worker():
    while True:
        job = _queue.get()
        try:
            job.state = "running"
            job.t_start = time.time()
            job.stage = "prep"
            cmd = [_PY, "-u", str(ROOT / "run_pitchfix_job.py"),
                   "--job-dir", str(job.workdir),
                   "--gate", "1" if job.gate else "0",
                   "--denoise", "1" if job.denoise else "0",
                   "--multispk", "1" if job.multispk else "0",
                   "--tempo", "1" if job.tempo else "0",
                   "--octave", "1" if job.octave else "0",
                   "--f0-mode", "hybrid" if job.f0_hybrid else "crepe",
                   "--backend", job.backend,
                   "--gpu", str(GPU)]
            LOG.info("[%s] start gate=%s denoise=%s multispk=%s tempo=%s "
                     "octave=%s f0_hybrid=%s backend=%s", job.id, job.gate,
                     job.denoise, job.multispk, job.tempo, job.octave,
                     job.f0_hybrid, job.backend)
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:
                line = line.strip()
                m = re.match(r"\[stage\] (\w+)", line)
                if m:
                    job.stage = m.group(1)
                    LOG.info("[%s] stage=%s", job.id, job.stage)
            rc = proc.wait()
            if rc == 0 and (job.workdir / "result.wav").exists():
                job.state = "done"
                job.stage = "done"
                job.out_path = job.workdir / "result.wav"
                job.duration_s = round(time.time() - job.t_start, 1)
                # 八度对齐结果(写进 stats 的 octave 字段) + hybrid f0 平移帧数
                for sf_name in ("samoye_stats.json", "multispk_stats.json",
                                "sifigan_stats.json"):
                    p = job.workdir / "work" / sf_name
                    if not p.exists():
                        continue
                    try:
                        st = json.loads(p.read_text(encoding="utf-8"))
                        oc = st.get("octave") or {}
                        job.octave_applied = bool(oc.get("octave_applied"))
                        job.octave_shift_st = int(oc.get("shift_st") or 0)
                        # 两侧平移帧数取用户+参考之和(报告用)
                        hx = 0
                        for key in ("f0_extractor_user", "f0_extractor_ref"):
                            hx += int((st.get(key) or {}).get(
                                "shifted_frames") or 0)
                        if hx:
                            job.f0_hybrid_frames = hx
                    except Exception:
                        pass
                LOG.info("[%s] done in %ss", job.id, job.duration_s)
            else:
                job.state = "failed"
                job.error = f"子进程退出码 {rc}(详见服务端日志)"
        except Exception as e:
            job.state = "failed"
            job.error = repr(e)[:500]
            LOG.exception("[%s] failed", job.id)
        finally:
            _queue.task_done()


# ---------------------------------------------------------------- 分块上传
def _up_new(name, filename, size):
    uid = uuid.uuid4().hex
    d = IO_ROOT / "uploads" / uid
    d.mkdir(parents=True, exist_ok=True)
    p = d / "blob"
    p.write_bytes(b"")
    rec = {"name": name, "filename": filename, "size": int(size),
           "path": p, "got": 0, "t": time.time()}
    with _UP_LOCK:
        _UP[uid] = rec
    return uid, rec


def _up_append(uid, idx, data):
    with _UP_LOCK:
        rec = _UP.get(uid)
        if rec is None:
            return None, "upload_id 不存在或已过期"
        off = idx * UP_CHUNK
        if off > rec["got"]:
            return rec, f"顺序错误: 期望 offset<={rec['got']}, 收到 {off}"
        with open(rec["path"], "r+b") as f:
            f.seek(off)
            f.write(data)
        rec["got"] = max(rec["got"], off + len(data))
        rec["t"] = time.time()
        return rec, None


# ---------------------------------------------------------------- HTTP
def parse_multipart(raw: bytes, ctype: str):
    msg = BytesParser(policy=email_default).parsebytes(
        b"Content-Type: " + ctype.encode() + b"\r\nMIME-Version: 1.0\r\n\r\n" + raw)
    fields, files = {}, {}
    if not msg.is_multipart():
        raise ValueError("不是 multipart 请求")
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        fn = part.get_filename()
        payload = part.get_payload(decode=True)
        if fn:
            files[name] = (fn, payload or b"")
        else:
            fields[name] = (payload or b"").decode("utf-8", "replace")
    return fields, files


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "pitchfix/1.0"

    def log_message(self, fmt, *a):
        LOG.info("%s - %s", self.address_string(), fmt % a)

    def _send(self, code, obj):
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    _CTYPES = {
        ".html": "text/html; charset=utf-8",
        ".js": "application/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".json": "application/json; charset=utf-8",
        ".wav": "audio/wav",
        ".m4a": "audio/mp4",
        ".mp3": "audio/mpeg",
    }

    def _send_audio_ranged(self, path: Path, download_name=None,
                           no_store=False):
        size = path.stat().st_size
        rng = self.headers.get("Range")
        start, end = 0, size - 1
        partial = False
        if rng:
            m = re.fullmatch(r"bytes=(\d*)-(\d*)", rng.strip())
            if m:
                a, b = m.group(1), m.group(2)
                if a:
                    start = int(a)
                    end = int(b) if b else size - 1
                elif b:
                    start = max(0, size - int(b))
                end = min(end, size - 1)
                if start > end or start >= size:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                partial = True
        length = end - start + 1
        self.send_response(206 if partial else 200)
        self.send_header("Content-Type",
                         self._CTYPES.get(path.suffix.lower(), "audio/mp4"))
        self.send_header("Content-Length", str(length))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control",
                         "no-store" if no_store else "public, max-age=3600")
        if partial:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        if download_name:
            self.send_header("Content-Disposition",
                             f'attachment; filename="{download_name}"')
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(start)
            remain = length
            while remain > 0:
                chunk = f.read(min(65536, remain))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return
                remain -= len(chunk)

    def _send_file(self, path: Path, download_name=None):
        if not path.is_file():
            self._send(404, {"error": "文件不存在"})
            return
        raw = path.read_bytes()
        ctype = self._CTYPES.get(path.suffix.lower(),
                                 "application/octet-stream")
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Accept-Ranges", "none")
        if path.suffix.lower() in (".html", ".htm"):
            self.send_header("Cache-Control", "no-cache, must-revalidate")
        if download_name:
            self.send_header("Content-Disposition",
                             f'attachment; filename="{download_name}"')
        self.end_headers()
        self.wfile.write(raw)

    # ---------------- GET ----------------
    def do_HEAD(self):
        """HEAD: Cloudflare/健康检查会发, 只回头不给体。"""
        p = self.path.split("?")[0]
        f = None
        if p in ("/", "/index.html"):
            f = WEB_DIR / "index.html"
        elif p == "/demo/peaks.json":
            f = WEB_DIR / "demo" / "peaks.json"
        else:
            m = re.fullmatch(r"/demo/([A-Za-z0-9_.-]+)\.m4a", p)
            if m:
                cand = WEB_DIR / "demo" / (m.group(1) + ".m4a")
                if cand.is_file():
                    f = cand
        if f is None or not f.is_file():
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        size = f.stat().st_size
        self.send_response(200)
        self.send_header("Content-Type",
                         self._CTYPES.get(f.suffix.lower(),
                                          "application/octet-stream"))
        self.send_header("Content-Length", str(size))
        self.send_header("Accept-Ranges", "bytes")
        if f.suffix.lower() in (".html", ".htm", ".json"):
            self.send_header("Cache-Control", "no-cache, must-revalidate")
        self.end_headers()

    def do_GET(self):
        p = self.path.split("?")[0]
        q = self.path.split("?")[1] if "?" in self.path else ""

        if p in ("/", "/index.html"):
            return self._send_file(WEB_DIR / "index.html")
        if p == "/demo/peaks.json":
            f = WEB_DIR / "demo" / "peaks.json"
            if not f.is_file():
                return self._send(404, {"error": "not found"})
            raw = f.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-cache, must-revalidate")
            self.end_headers()
            self.wfile.write(raw)
            return
        m = re.fullmatch(r"/demo/([A-Za-z0-9_.-]+)\.m4a", p)
        if m:
            f = WEB_DIR / "demo" / (m.group(1) + ".m4a")
            if not f.is_file():
                return self._send(404, {"error": "not found"})
            return self._send_audio_ranged(f)
        if p == "/health":
            return self._health()
        if p == "/status":
            with _q_lock:
                running = [o.snapshot() for o in _jobs.values()
                           if o.state == "running"]
                queued = _queue.qsize()
            return self._send(200, {"ok": True, "running": running,
                                    "queued": queued, "gpu": GPU})
        m = re.fullmatch(r"/job/([0-9a-f]{12})", p)
        if m:
            job = _jobs.get(m.group(1))
            if not job:
                return self._send(404, {"error": "任务不存在或已过期"})
            return self._send(200, job.snapshot())
        m = re.fullmatch(r"/audio/([0-9a-f]{12})", p)
        if m:
            job = _jobs.get(m.group(1))
            if not job or job.state != "done" or not job.out_path:
                return self._send(404, {"error": "结果不存在"})
            name = None
            if "download=1" in q:
                base = (Path(job.user_name).stem
                        if job.user_name else job.id)
                name = base + ("_gated" if job.gate else "") \
                    + ("_tempo" if job.tempo else "") + "_fixed.wav"
            return self._send_audio_ranged(job.out_path, name, no_store=True)
        return self._send(404, {"error": "not found"})

    def _health(self):
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,memory.used,"
                               "utilization.gpu",
                 "--format=csv,noheader"], capture_output=True, text=True,
                timeout=10)
            gpus = [l.strip() for l in out.stdout.strip().splitlines()
                    if l.strip()]
        except Exception as e:
            gpus = [f"nvidia-smi 失败: {e}"]
        with _q_lock:
            qn = _queue.qsize()
        self._send(200, {"ok": True, "service": "pitchfix",
                         "gpu": GPU, "gpu_info": gpus[GPU]
                         if len(gpus) > GPU else gpus, "queued": qn})

    # ---------------- POST ----------------
    def do_POST(self):
        p = self.path.split("?")[0]
        n = int(self.headers.get("Content-Length") or 0)
        routes = {"/up/init": self._up_init, "/up/chunk": self._up_chunk,
                  "/up/finish": self._up_finish, "/submit2": self._submit2}
        fn = routes.get(p)
        if fn is None:
            return self._send(404, {"error": "not found"})
        return fn(n)

    def _read_body(self, n):
        buf = bytearray()
        while len(buf) < n:
            c = self.rfile.read(min(1 << 20, n - len(buf)))
            if not c:
                break
            buf.extend(c)
        return bytes(buf)

    def _up_init(self, n):
        try:
            b = json.loads(self._read_body(n).decode("utf-8"))
            name = str(b["name"])
            fn = str(b.get("filename") or "a.wav")
            size = int(b["size"])
            if name not in ("user", "ref"):
                raise ValueError("name 只能是 user / ref")
            if size <= 0 or size > 400 * 1024 * 1024:
                raise ValueError(f"size 非法: {size}")
        except Exception as e:
            return self._send(400, {"error": f"init 参数无效: {e}"})
        uid, rec = _up_new(name, fn, size)
        LOG.info("[up %s] init name=%s size=%d", uid[:8], name, size)
        self._send(200, {"ok": True, "upload_id": uid, "chunk": UP_CHUNK})

    def _up_chunk(self, n):
        try:
            fields, files = parse_multipart(self._read_body(n),
                                            self.headers.get("Content-Type",
                                                             ""))
            uid = fields["upload_id"].strip()
            idx = int(fields["idx"])
            data = files["data"][1]
        except Exception as e:
            return self._send(400, {"error": f"chunk 参数无效: {e}"})
        rec, err = _up_append(uid, idx, data)
        if rec is None:
            return self._send(404, {"error": err})
        if err:
            return self._send(409, {"error": err, "got": rec["got"]})
        self._send(200, {"ok": True, "got": rec["got"], "size": rec["size"]})

    def _up_finish(self, n):
        try:
            b = json.loads(self._read_body(n).decode("utf-8"))
            uid = str(b["upload_id"]).strip()
        except Exception as e:
            return self._send(400, {"error": f"finish 参数无效: {e}"})
        with _UP_LOCK:
            rec = _UP.get(uid)
            if rec is None:
                return self._send(404, {"error": "upload_id 不存在或已过期"})
            got, size = rec["got"], rec["size"]
        if got != size:
            return self._send(400,
                              {"error": f"上传不完整: 收到 {got}/{size} 字节"})
        self._send(200, {"ok": True, "name": rec["name"], "size": size,
                         "filename": rec["filename"], "upload_id": uid})

    def _submit2(self, n):
        try:
            b = json.loads(self._read_body(n).decode("utf-8"))
            uu = str(b["user_upload"])
            ru = str(b["ref_upload"])
            ufn = str(b.get("user_name") or "user.wav")
            rfn = str(b.get("ref_name") or "ref.wav")
            opts = b.get("opts") or {}
        except Exception as e:
            return self._send(400, {"error": f"submit2 参数无效: {e}"})
        with _UP_LOCK:
            ur = _UP.get(uu)
            rr = _UP.get(ru)
        if ur is None or rr is None:
            return self._send(400, {"error": "上传记录不存在或已过期, 请重传"})
        for r in (ur, rr):
            if r["got"] != r["size"]:
                return self._send(400, {"error": f"{r['name']} 上传不完整"})
        jid = uuid.uuid4().hex[:12]
        wd = WEB_IO / jid
        for r in (ur, rr):
            sub = wd / r["name"]
            sub.mkdir(parents=True, exist_ok=True)
            ext = Path(r["filename"]).suffix or ".wav"
            shutil.copyfile(r["path"], sub / (r["name"] + ext))
        gate = bool(opts.get("gate", False))
        denoise = bool(opts.get("denoise", True))
        multispk = bool(opts.get("multispk", False))
        tempo = bool(opts.get("tempo", False))
        octave = bool(opts.get("octave", False))
        f0_hybrid = bool(opts.get("f0_hybrid", False))
        backend = "sifigan" if str(opts.get("backend", "samoye")).lower() == "sifigan" else "samoye"
        job, pos = submit_job(jid, wd, gate, ufn, rfn, denoise=denoise,
                              multispk=multispk, tempo=tempo, octave=octave,
                              f0_hybrid=f0_hybrid, backend=backend)
        LOG.info("[%s] submit2 gate=%s denoise=%s multispk=%s tempo=%s "
                 "octave=%s f0_hybrid=%s backend=%s 入队", job.id, gate, denoise,
                 multispk, tempo, octave, f0_hybrid, backend)
        self._send(200, {"ok": True, "job": job.id, "position": pos,
                         "estimate_s": 300})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18002)
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    global GPU
    GPU = args.gpu
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(),
                  logging.FileHandler(ROOT / "logs" / "server.log")])
    IO_ROOT.mkdir(parents=True, exist_ok=True)
    WEB_IO.mkdir(parents=True, exist_ok=True)
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "web" / "demo").mkdir(parents=True, exist_ok=True)
    for i in range(args.workers):
        threading.Thread(target=_worker, daemon=True,
                         name=f"worker-{i}").start()
    threading.Thread(target=_gc_jobs, daemon=True).start()
    srv = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    LOG.info("端点: GET / (网页) /health /status /job/<id> /audio/<id> "
             "/demo/<name>.m4a; POST /up/* /submit2  port=%d gpu=%d",
             args.port, GPU)
    srv.serve_forever()


if __name__ == "__main__":
    main()
