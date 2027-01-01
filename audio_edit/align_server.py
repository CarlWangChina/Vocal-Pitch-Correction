#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p40 对齐服务端: 纯 stdlib HTTP, 包装 p40_align.py。

端点:
  GET  /health          -> {"ok": true, "ckpt_step": 193001, "gpu": ...}
  POST /align           -> 同步接口(兼容旧调用), 体为 JSON, 直接返回 audio_base64
  GET  /                -> 网页(web/index.html)
  POST /submit          -> multipart 上传 user/ref + opts, 入队, 立即返回 job
   GET  /job/<id>        -> {"state":"queued|running|done|failed","position":N,...}
  GET  /status          -> {"running":[...], "queued":N}
  GET  /audio/<id>      -> 结果 wav (?download=1 作为附件)

服务不常驻模型: 每个任务起一个 p40_align.py 子进程(加载约 25s + 推理)。
对 p40 的 8 卡是刻意设计 —— 模型常驻会占 1 张卡不放, 而子进程跑完即释放,
多请求可分发到不同 GPU。

任务队列: /submit 的任务先进 queued, 由 worker 线程取到空闲 GPU 才 running,
其余排队; /job/<id> 的 position 是"前面还有几个", 0 表示正在处理。
"""
from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from email.parser import BytesParser
from email.policy import default as email_default
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOG = logging.getLogger("align_server")

GPUS = [0, 1, 2, 3, 4, 5, 6, 7]
_gpu_lock = threading.Lock()
_busy = set()
_io_lock = threading.Lock()

WEB_DIR = ROOT / "web"
IO_ROOT = Path("/tmp/p40_align_io")
WEB_IO = IO_ROOT / "web"
JOB_TTL_S = 24 * 3600


def pick_gpu():
    """拿一张空闲卡; 都在忙就回落到 0。"""
    with _gpu_lock:
        for g in GPUS:
            if g not in _busy:
                _busy.add(g)
                return g
        return 0


def release_gpu(g):
    with _gpu_lock:
        _busy.discard(g)


def materialize(body, key, workdir):
    """base64 优先, 其次 path。返回本地路径。"""
    b64 = body.get(f"{key}_audio_base64")
    if b64:
        raw = base64.b64decode(b64)
        ext = body.get(f"{key}_audio_ext", "wav").lstrip(".")
        p = workdir / f"{key}.{ext}"
        p.write_bytes(raw)
        return p
    p = body.get(f"{key}_audio_path")
    if not p:
        raise ValueError(f"缺少 {key}_audio_path 或 {key}_audio_base64")
    pp = Path(p)
    if not pp.is_file():
        raise ValueError(f"{key} 音频不存在: {p}")
    return pp


def validate(body):
    """形状校验, 不占 GPU。"""
    if not isinstance(body, dict):
        raise ValueError("请求体必须是 JSON 对象")
    has_user = bool(body.get("user_audio_base64") or body.get("user_audio_path"))
    has_ref = bool(body.get("ref_audio_base64") or body.get("ref_audio_path"))
    if not has_user:
        raise ValueError("缺少 user_audio_path / user_audio_base64")
    if not has_ref:
        raise ValueError("缺少 ref_audio_path / ref_audio_base64")
    ms = body.get("max_seconds", 0)
    if not isinstance(ms, (int, float)) or ms < 0:
        raise ValueError("max_seconds 必须是非负数")
    ss = body.get("start_sec", 0)
    if not isinstance(ss, (int, float)) or ss < 0:
        raise ValueError("start_sec 必须是非负数")
    for k, dflt in (("svc", True), ("auto_align", False), ("align_enh", False)):
        v = body.get(k, dflt)
        if not isinstance(v, bool):
            raise ValueError(f"{k} 必须是布尔")


# p40_align.py 的日志 -> 阶段名。顺序敏感(后匹配的覆盖前面的)。
_STAGE_RULES = [
    (re.compile(r"加载 samoye SVC|SVC: 内容"), "svc"),
    (re.compile(r"SVC 完成"), "infer"),
    (re.compile(r"自动对齐|align_enh"), "preprocess"),
    (re.compile(r"窗口:|加载特征提取器"), "infer"),
    (re.compile(r"完成:"), "done"),
]


def run_align(user_p, ref_p, out_p, gpu, svc, max_seconds, start_sec,
              auto_align=False, align_enh=False, job_dir=None, on_stage=None):
    """跑一次 p40_align.py。on_stage(name) 用于网页显示进度。"""
    # 关键: CUDA_VISIBLE_DEVICES=<gpu> 会把这张卡重编号为 cuda:0。
    # 子进程里必须用 --gpu 0, 否则 "invalid device ordinal"。
    cmd = [
        str(ROOT / ".venv_py" if (ROOT / ".venv_py").exists()
            else "/home/xiaoyu/anaconda3/envs/diffpitcher/bin/python"),
        "-u", str(ROOT / "p40_align.py"),
        "--user-audio", str(user_p),
        "--ref-audio", str(ref_p),
        "--out-audio", str(out_p),
        "--gpu", "0",
        "--max-seconds", str(max_seconds),
        "--start-sec", str(start_sec),
    ]
    if not svc:
        cmd.append("--no-svc")
    if auto_align:
        cmd.append("--auto-align")
        if job_dir:
            cmd += ["--align-report", str(Path(job_dir) / "align_report.json")]
    if align_enh:
        cmd.append("--align-enh")
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["OMP_NUM_THREADS"] = "8"
    t0 = time.time()
    pr = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace",
                          env=env, cwd=str(ROOT), bufsize=1)
    tail = []
    stage = None
    for line in pr.stdout:                     # 逐行读, 顺便更新阶段
        line = line.rstrip("\n")
        tail.append(line)
        if len(tail) > 60:
            tail.pop(0)
        for rx, name in _STAGE_RULES:
            if rx.search(line):
                if name != stage:
                    stage = name
                    if on_stage:
                        try:
                            on_stage(name)
                        except Exception:
                            pass
                break
    rc = pr.wait()
    if rc != 0:
        msg = "\n".join([l for l in tail if l.strip()][-25:])
        raise RuntimeError(f"p40_align.py 退出码 {rc}\n{msg}")
    info = {"elapsed_s": round(time.time() - t0, 1)}
    try:
        import wave
        with wave.open(str(out_p), "rb") as w:
            dur = w.getnframes() / w.getframerate()
        info["T_frames"] = int(round(dur * 25))
    except Exception:
        pass
    return info


# ---------------------------------------------------------------- 任务队列
class Job:
    __slots__ = ("id", "state", "stage", "created", "started", "finished",
                 "elapsed_s", "error", "out_path", "user_name", "ref_name",
                 "opts", "info", "workdir")

    def __init__(self, jid, workdir, opts, user_name, ref_name):
        self.id = jid
        self.state = "queued"
        self.stage = "queued"
        self.created = time.time()
        self.started = None
        self.finished = None
        self.elapsed_s = None
        self.error = None
        self.out_path = None
        self.user_name = user_name
        self.ref_name = ref_name
        self.opts = opts
        self.info = {}
        self.workdir = workdir

    def snapshot(self):
        d = {"job": self.id, "state": self.state, "stage": self.stage,
             "user_name": self.user_name, "ref_name": self.ref_name}
        if self.state == "queued":
            d["position"] = _queue_position(self.id)
        if self.started:
            d["elapsed_s"] = round(time.time() - self.started, 1)
        if self.finished and self.started:
            d["elapsed_s"] = round(self.finished - self.started, 1)
        if self.error:
            d["error"] = self.error
        if self.state == "done":
            d.update({k: v for k, v in self.info.items() if k != "T_frames"})
            d["svc_used"] = bool(self.opts.get("svc"))
            d["align_enh_used"] = bool(self.opts.get("align_enh"))
            d["out_name"] = (
                (Path(self.user_name).stem if self.user_name else self.id)
                + "_aligned.wav")
            try:
                import wave
                with wave.open(str(self.out_path), "rb") as w:
                    d["duration_s"] = round(w.getnframes() / w.getframerate(), 2)
                    d["sr"] = w.getframerate()
                    d["svr"] = f"{w.getframerate() // 1000}kHz"
            except Exception:
                pass
        return d


_jobs: "OrderedDict[str, Job]" = OrderedDict()
_queue: list[str] = []
_q_lock = threading.Lock()
_work_cv = threading.Condition(_q_lock)


def _queue_position(jid):
    """前面还有几个任务(在跑的 + 排在前面等着的)。

    只数 _queue 会漏掉"已被 worker 取走但还没跑完"的任务 —— worker 在
    pop 的瞬间就把 state 改成 running, 外部看到的是 position=0 却又在等,
    语义错了。这里把 running 的也算进去。
    """
    with _q_lock:
        if jid not in _queue:
            return 0                 # 已在跑
        idx = _queue.index(jid)
        n_running = sum(1 for o in _jobs.values() if o.state == "running")
        return n_running + idx


def submit_job(workdir, opts, user_name, ref_name):
    jid = uuid.uuid4().hex[:12]
    job = Job(jid, workdir, opts, user_name, ref_name)
    with _work_cv:
        _jobs[jid] = job
        _queue.append(jid)
        _work_cv.notify()
    # 位置要在锁外按统一口径算: worker 可能已把别人的任务取走,
    # 只数 _queue 的下标会少算正在跑的那些
    pos = _queue_position(jid)
    LOG.info("[%s] 入队 position=%d opts=%s", jid, pos, opts)
    return job, pos


def _worker(idx):
    while True:
        with _work_cv:
            while not _queue:
                _work_cv.wait()
            jid = _queue.pop(0)
            job = _jobs.get(jid)
            if job is None:
                continue
            job.state = "running"
            job.stage = "preprocess"
            job.started = time.time()
        gpu = pick_gpu()
        try:
            _run_job(job, gpu)
        except Exception as e:
            LOG.exception("[%s] 失败", jid)
            job.state = "failed"
            job.error = str(e)
            job.finished = time.time()
        finally:
            release_gpu(gpu)


def _run_job(job, gpu):
    wd = job.workdir
    user_p = wd / "user" / ("user" + Path(job.user_name or "a.wav").suffix
                            if job.user_name else "user.wav")
    ref_p = wd / "ref" / ("ref" + Path(job.ref_name or "b.wav").suffix
                          if job.ref_name else "ref.wav")
    out_p = wd / "out.wav"

    def on_stage(s):
        job.stage = s
        LOG.info("[%s] stage=%s", job.id, s)

    LOG.info("[%s] gpu=%d 开始", job.id, gpu)
    info = run_align(user_p, ref_p, out_p, gpu,
                     bool(job.opts.get("svc")),
                     float(job.opts.get("max_seconds", 0)),
                     0.0,
                     auto_align=True,
                     align_enh=bool(job.opts.get("align_enh")),
                     job_dir=wd, on_stage=on_stage)
    if not out_p.is_file():
        raise RuntimeError("推理未产出文件")
    job.out_path = out_p
    job.info = info
    rpt = wd / "align_report.json"
    if rpt.is_file():
        try:
            job.info["align"] = json.loads(rpt.read_text())
        except Exception:
            pass
    job.state = "done"
    job.stage = "done"
    job.finished = time.time()
    LOG.info("[%s] 完成 %.1fs", job.id, (job.finished - job.started))


def _gc_jobs():
    """清掉超过 TTL 的任务目录(后台线程)。"""
    while True:
        time.sleep(1800)
        now = time.time()
        with _q_lock:
            dead = [j for j, o in _jobs.items()
                    if o.state in ("done", "failed") and o.finished
                    and now - o.finished > JOB_TTL_S]
            for j in dead:
                o = _jobs.pop(j, None)
                if o:
                    shutil.rmtree(o.workdir, ignore_errors=True)
        if dead:
            LOG.info("清理过期任务 %d 个", len(dead))


# ---------------------------------------------------------------- HTTP
def parse_multipart(raw: bytes, ctype: str):
    """极简 multipart 解析 -> {name: (filename, bytes)} / {name: str}。"""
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
    server_version = "p40-align/2.0"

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

    def _send_file(self, path: Path, download_name=None):
        if not path.is_file():
            self._send(404, {"error": "文件不存在"})
            return
        raw = path.read_bytes()
        ctype = "audio/wav" if path.suffix.lower() == ".wav" else "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Accept-Ranges", "none")
        if download_name:
            self.send_header("Content-Disposition",
                             f'attachment; filename="{download_name}"')
        self.end_headers()
        self.wfile.write(raw)

    # ---------------- GET ----------------
    def do_GET(self):
        p = self.path.split("?")[0]
        q = self.path.split("?")[1] if "?" in self.path else ""

        if p in ("/", "/index.html"):
            return self._send_file(WEB_DIR / "index.html")
        if p == "/health":
            return self._health()
        if p == "/status":
            with _q_lock:
                running = [o.snapshot() for o in _jobs.values()
                           if o.state == "running"]
                queued = len(_queue)
            return self._send(200, {"ok": True, "running": running,
                                    "queued": queued})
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
                name = (Path(job.user_name).stem if job.user_name else job.id) + "_aligned.wav"
            return self._send_file(job.out_path, name)
        return self._send(404, {"error": "not found"})

    def _health(self):
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
                 "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
            gpus = [l.strip() for l in out.stdout.strip().splitlines() if l.strip()]
        except Exception as e:
            gpus = [f"nvidia-smi 失败: {e}"]
        with _q_lock:
            queued = len(_queue)
        self._send(200, {"ok": True, "ckpt": str(self.server.ckpt),
                         "ckpt_step": self.server.ckpt_step,
                         "busy_gpus": sorted(_busy), "gpus": gpus,
                         "queued": queued})

    # ---------------- POST ----------------
    def do_POST(self):
        p = self.path.split("?")[0]
        n = int(self.headers.get("Content-Length") or 0)
        if p == "/submit":
            return self._submit(n)
        if p != "/align":
            return self._send(404, {"error": "not found"})
        if n <= 0 or n > 200 * 1024 * 1024:
            return self._send(400, {"error": f"Content-Length 非法: {n}"})
        try:
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            validate(body)
        except Exception as e:
            return self._send(400, {"error": f"请求无效: {e}"})

        job = uuid.uuid4().hex[:12]
        gpu = pick_gpu()
        workdir = IO_ROOT / job
        workdir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        try:
            user_p = materialize(body, "user", workdir)
            ref_p = materialize(body, "ref", workdir)
            svc = body.get("svc", True)
            auto_align = body.get("auto_align", False)
            align_enh = body.get("align_enh", False)
            max_seconds = float(body.get("max_seconds", 0))
            start_sec = float(body.get("start_sec", 0))
            out_p = workdir / "out.wav"
            LOG.info("[%s] gpu=%d svc=%s auto=%s enh=%s max=%.1fs user=%s ref=%s",
                     job, gpu, svc, auto_align, align_enh, max_seconds,
                     user_p.name, ref_p.name)
            info = run_align(user_p, ref_p, out_p, gpu, svc, max_seconds,
                             start_sec, auto_align=auto_align,
                             align_enh=align_enh, job_dir=workdir)
            if not out_p.is_file():
                raise RuntimeError("推理未产出文件")
            rpt = workdir / "align_report.json"
            if (auto_align or align_enh) and rpt.is_file():
                try:
                    info["align"] = json.loads(rpt.read_text())
                except Exception:
                    pass
            b64 = base64.b64encode(out_p.read_bytes()).decode("ascii")
            import wave
            with wave.open(str(out_p), "rb") as w:
                dur = w.getnframes() / w.getframerate()
                sr, ch = w.getframerate(), w.getnchannels()
            LOG.info("[%s] 完成 %.1fs 音频 %.1f 秒", job, dur, time.time() - t0)
            self._send(200, {
                "ok": True, "audio_base64": b64, "duration_s": round(dur, 3),
                "sr": sr, "channels": ch, "svc_used": svc,
                "auto_align_used": bool(auto_align),
                "align_enh_used": bool(align_enh),
                "elapsed_s": round(time.time() - t0, 1), **info,
            })
        except Exception as e:
            LOG.exception("[%s] 失败", job)
            self._send(500, {"error": str(e), "job": job})
        finally:
            release_gpu(gpu)
            shutil.rmtree(workdir, ignore_errors=True)

    def _submit(self, n):
        if n <= 0 or n > 400 * 1024 * 1024:
            return self._send(400, {"error": f"上传过大或为空: {n} 字节"})
        ctype = self.headers.get("Content-Type", "")
        if "multipart/form-data" not in ctype:
            return self._send(400, {"error": "需要 multipart/form-data"})
        try:
            fields, files = parse_multipart(self.rfile.read(n), ctype)
        except Exception as e:
            return self._send(400, {"error": f"解析上传失败: {e}"})
        if "user" not in files or "ref" not in files:
            return self._send(400, {"error": "需要同时上传 user 与 ref 两个文件"})
        try:
            opts = json.loads(fields.get("opts") or "{}")
        except Exception:
            opts = {}
        ufn, uraw = files["user"]
        rfn, rraw = files["ref"]
        if not uraw or not rraw:
            return self._send(400, {"error": "上传文件为空"})

        jid = uuid.uuid4().hex[:12]
        wd = WEB_IO / jid
        (wd / "user").mkdir(parents=True, exist_ok=True)
        (wd / "ref").mkdir(parents=True, exist_ok=True)
        uext = Path(ufn).suffix or ".wav"
        rext = Path(rfn).suffix or ".wav"
        (wd / "user" / ("user" + uext)).write_bytes(uraw)
        (wd / "ref" / ("ref" + rext)).write_bytes(rraw)

        opts = {"svc": bool(opts.get("svc", True)),
                "align_enh": bool(opts.get("align_enh", False)),
                "align_key": bool(opts.get("align_key", True)),
                "max_seconds": 0}
        job, pos = submit_job(wd, opts, ufn, rfn)
        self._send(200, {"ok": True, "job": job.id, "position": pos,
                         "estimate_s": 120})


def _start_workers(n):
    for i in range(n):
        t = threading.Thread(target=_worker, args=(i,), daemon=True,
                             name=f"worker-{i}")
        t.start()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--ckpt", default=str(ROOT / "models/audio_align_ace_rvq/latest.pt"))
    p.add_argument("--workers", type=int, default=4,
                   help="并发任务数(等于同时占用的 GPU 数)")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s",
                        datefmt="%H:%M:%S")
    for n in ("urllib3", "filelock"):
        logging.getLogger(n).setLevel(logging.WARNING)

    ckpt_step = 0
    try:
        import torch
        obj = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        ckpt_step = int(obj.get("step", 0))
        del obj
    except Exception as e:
        LOG.warning("读 ckpt 的 step 失败: %s", e)

    IO_ROOT.mkdir(parents=True, exist_ok=True)
    WEB_IO.mkdir(parents=True, exist_ok=True)
    _start_workers(max(1, args.workers))
    threading.Thread(target=_gc_jobs, daemon=True).start()

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.ckpt = args.ckpt
    srv.ckpt_step = ckpt_step
    LOG.info("p40 对齐服务: http://%s:%d  ckpt=%s step=%d workers=%d",
             args.host, args.port, args.ckpt, ckpt_step, args.workers)
    LOG.info("端点: GET / (网页) /health /status /job/<id> /audio/<id>")
    LOG.info("      POST /submit (multipart) /align (JSON, 同步)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        LOG.info("收到中断, 退出")
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
