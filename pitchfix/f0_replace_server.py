from contextlib import asynccontextmanager
from fastapi import FastAPI
import asyncio
import base64
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import urllib.parse

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from f0_replace_worker import WorkerPool
from align_support import AlignmentResourceCache

pool = None

# ---------- 音频格式检测 ----------

# 常见音频格式的魔数签名
_AUDIO_MAGIC_BYTES = [
    (b"ID3",          ".mp3"),   # MP3 with ID3v2 tag
    (b"\xff\xfb",     ".mp3"),   # MPEG1 Layer3
    (b"\xff\xf3",     ".mp3"),   # MPEG2 Layer3
    (b"\xff\xf2",     ".mp3"),   # MPEG2.5 Layer3
    (b"\xff\xfa",     ".mp3"),   # MPEG1 Layer2 (less common)
    (b"RIFF",         ".wav"),   # WAV
    (b"fLaC",         ".flac"),  # FLAC
    (b"OggS",         ".ogg"),   # OGG / OPUS
    (b"\x00\x00\x00\x1c\x66\x74\x79\x70", ".m4a"),  # M4A (MP4 container)
    (b"\x00\x00\x00\x20\x66\x74\x79\x70", ".m4a"),  # M4A (MP4, 32-byte header)
    (b"ftyp",         ".m4a"),   # fallback ftyp (MP4 family)
]


def sniff_audio_extension(raw: bytes) -> str:
    """根据文件头魔数推断音频文件扩展名，无法识别时返回 .audio。"""
    for magic, ext in _AUDIO_MAGIC_BYTES:
        if raw.startswith(magic):
            return ext
    # M4A 的 ftyp 不一定在最开头（前面可能有 4/8 字节的 box size+type），
    # 所以单独检查偏移 4 处的 ftyp
    if len(raw) >= 8 and raw[4:8] == b"ftyp":
        return ".m4a"
    return ".audio"


def _ffmpeg_installed() -> bool:
    """检测 ffmpeg 是否可用。"""
    return shutil.which("ffmpeg") is not None


def convert_to_mp3(wav_bytes: bytes) -> bytes:
    """使用 ffmpeg 将 WAV 字节流转码为 MP3 字节流 (CBR 320k)。"""
    if not _ffmpeg_installed():
        raise RuntimeError("ffmpeg not found on PATH – cannot convert to mp3")

    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel", "error",
            "-y",
            "-f", "wav",          # 输入格式
            "-i", "pipe:0",       # stdin
            "-codec:a", "libmp3lame",
            "-b:a", "320k",
            "-f", "mp3",          # 输出格式
            "pipe:1",             # stdout
        ],
        input=wav_bytes,
        capture_output=True,
        check=True,
    )
    return proc.stdout


# ---------- 生命周期 ----------

@asynccontextmanager
async def lifespan(app: FastAPI):
    global pool
    gpu_ids_env = os.getenv("PITCHFIX_GPU_IDS") or os.getenv("GPU_IDS", "0")  # 兼容环境变量名
    gpu_ids = [int(x.strip()) for x in gpu_ids_env.split(",") if x.strip()]
    if not gpu_ids:
        gpu_ids = [0]

    pool = WorkerPool(gpu_ids)
    yield

    if pool is not None:
        pool.shutdown()
        pool = None


app = FastAPI(lifespan=lifespan)


# ---------- 端点 ----------

@app.post("/render")
async def render_api(request: dict):
    """
    请求示例:
    {
        "ref_wave_path": "...",
        "wav_wave_path": "...",
        "out_wave_path": "...",
        "shift": 0
    }
    """
    if pool is None:
        return {"status": "error", "error": "Worker pool not initialized"}

    result = await pool.submit(request)
    return result


@app.post("/render_base64")
async def render_base64_api(request: dict):
    """
    接收 base64 编码的音频数据，处理后返回 base64 编码的 mp3。

    请求示例:
    {
        "ref_wave_base64": "<base64 of reference audio>",
        "wav_wave_base64": "<base64 of user audio>",
        "shift": 0,
        ... 其余参数同 /render
    }

    返回:
    {
        "status": "ok",
        "base64": "<base64 of output mp3>",
        ... 其余同 /render 的返回字段
    }
    """
    if pool is None:
        return {"status": "error", "error": "Worker pool not initialized"}

    ref_b64 = request.get("ref_wave_base64")
    wav_b64 = request.get("wav_wave_base64")

    if not ref_b64 or not wav_b64:
        return {"status": "error", "error": "ref_wave_base64 and wav_wave_base64 are required"}

    # 解码 base64
    try:
        ref_raw = base64.b64decode(ref_b64)
        wav_raw = base64.b64decode(wav_b64)
    except Exception as e:
        return {"status": "error", "error": f"Base64 decode failed: {e}"}

    # 写入临时文件（根据魔数自动添加后缀，方便后续工具识别）
    tmp_dir = tempfile.mkdtemp(prefix="pitchfix_")
    ref_path = os.path.join(tmp_dir, f"ref{sniff_audio_extension(ref_raw)}")
    wav_path = os.path.join(tmp_dir, f"wav{sniff_audio_extension(wav_raw)}")
    out_path = os.path.join(tmp_dir, "output.wav")

    try:
        with open(ref_path, "wb") as f:
            f.write(ref_raw)
        with open(wav_path, "wb") as f:
            f.write(wav_raw)

        # 构造 worker 请求（用临时文件路径替代）
        worker_request = {
            **{k: v for k, v in request.items()
               if k not in ("ref_wave_base64", "wav_wave_base64")},
            "ref_wave_path": ref_path,
            "wav_wave_path": wav_path,
            "out_wave_path": out_path,
        }

        result = await pool.submit(worker_request)

        # 将输出 WAV 转码为 MP3 并 base64 编码
        if result.get("status") == "ok" and os.path.exists(out_path):
            with open(out_path, "rb") as f:
                wav_bytes = f.read()

            mp3_bytes = convert_to_mp3(wav_bytes)
            result["base64"] = base64.b64encode(mp3_bytes).decode("utf-8")
        else:
            result["base64"] = None

        return result

    except subprocess.CalledProcessError as e:
        return {"status": "error", "error": f"ffmpeg conversion failed: {e.stderr.decode() if e.stderr else str(e)}"}
    except Exception as e:
        return {"status": "error", "error": str(e)}
    finally:
        # 清理临时文件
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------- 修音旁路：低质量阈值时跳过修音，原音频直出 ----------

# max_do_render_avg_cost 低于此值时，跳过修音处理，直接返回原音频
MIN_DO_RENDER_AVG_COST = float(
    os.environ.get("TUNE_MIN_DO_RENDER_AVG_COST", "0.2")
)


def _any_to_mp3(raw_bytes: bytes) -> bytes:
    """使用 ffmpeg 将任意音频格式转码为 MP3 (CBR 320k)。"""
    if not _ffmpeg_installed():
        raise RuntimeError("ffmpeg not found on PATH – cannot convert to mp3")
    suffix = sniff_audio_extension(raw_bytes)
    with tempfile.NamedTemporaryFile(
        suffix=suffix, delete=False
    ) as f:
        f.write(raw_bytes)
        tmp_in = f.name
    try:
        proc = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner", "-loglevel", "error", "-y",
                "-i", tmp_in,
                "-codec:a", "libmp3lame",
                "-b:a", "320k",
                "-f", "mp3",
                "pipe:1",
            ],
            capture_output=True,
            check=True,
        )
        return proc.stdout
    finally:
        os.unlink(tmp_in)


# ---------- 修音旁路专用端点：服务端解析并缓存参考音频 ----------

def _ref_audio_location_from_music_id(music_id: str) -> str:
    """根据 music_id 构建本地路径或 HTTP URL。

    支持 TUNE_REF_AUDIO_BASE 配置为本地 NFS 路径或 CDN HTTP URL。
    """
    mid = str(music_id)
    base = os.environ.get(
        "TUNE_REF_AUDIO_BASE",
        "https://nfsfile.meiktv.com/data/nfs/vocals_3",
    ).rstrip("/")
    relative = f"{mid[:2]}/{mid[2:4]}/{mid}.m4a"
    if urllib.parse.urlparse(base).scheme in {"http", "https"}:
        return f"{base}/{relative}"
    return os.path.join(base, relative)


def _materialize_reference(music_id: str, destination: pathlib.Path) -> str:
    """Resolve one reference, reusing the bounded alignment LFU cache for HTTP."""
    location = _ref_audio_location_from_music_id(music_id)
    if urllib.parse.urlparse(location).scheme not in {"http", "https"}:
        if not os.path.isfile(location) or os.path.getsize(location) <= 0:
            raise FileNotFoundError(
                f"Reference audio not found (music_id={music_id}): {location}"
            )
        return location

    cache = AlignmentResourceCache(
        root=pathlib.Path(
            os.environ.get("TUNE_REF_CACHE_DIR", "/var/cache/v10-align")
        ),
        max_bytes=int(
            os.environ.get(
                "TUNE_REF_CACHE_MAX_BYTES",
                str(5 * 1024 * 1024 * 1024),
            )
        ),
        min_free_bytes=int(
            os.environ.get(
                "TUNE_REF_CACHE_MIN_FREE_BYTES",
                str(1024 * 1024 * 1024),
            )
        ),
        lock_timeout_seconds=float(
            os.environ.get("TUNE_REF_CACHE_LOCK_TIMEOUT_SECONDS", "2")
        ),
    )
    timeout_seconds = float(
        os.environ.get("TUNE_REF_DOWNLOAD_TIMEOUT_SECONDS", "120")
    )
    resolved, _, _ = cache.fetch_to(
        location,
        destination,
        timeout_seconds,
    )
    if not resolved.is_file() or resolved.stat().st_size <= 0:
        raise RuntimeError(
            f"Reference audio download is empty (music_id={music_id}): {location}"
        )
    return str(resolved)


@app.post("/render_by_music_id")
async def render_by_music_id_api(request: dict):
    """
    修音旁路专用端点：调用方只需传 music_id + 用户音频 base64，
    服务端自行从本地目录或 HTTP 下载参考伴奏；HTTP 资源复用 5 GiB LFU 缓存。

    请求示例:
    {
        "music_id": "12345678",
        "wav_wave_base64": "<base64 of user audio>",
        "shift": 0,
        "dtw_match": "contact",
        "max_do_render_avg_cost": 0.28
    }

    返回:
    {
        "status": "ok",
        "base64": "<base64 of output mp3>",
        ...
    }
    """
    if pool is None:
        return {"status": "error", "error": "Worker pool not initialized"}

    music_id = str(request.get("music_id", "")).strip()
    wav_b64 = request.get("wav_wave_base64")

    if not music_id:
        return {"status": "error", "error": "music_id is required"}
    if not wav_b64:
        return {"status": "error", "error": "wav_wave_base64 is required"}

    # 解码用户音频 base64
    try:
        wav_raw = base64.b64decode(wav_b64)
    except Exception as e:
        return {"status": "error", "error": f"Base64 decode failed: {e}"}

    # 低质量阈值：跳过修音，原音频直出
    max_cost = float(request.get("max_do_render_avg_cost", 0.28))
    import logging as _logging
    _logging.getLogger("pitchfix.bypass").warning(
        "render_by_music_id music_id=%s max_do_render_avg_cost=%s "
        "MIN_DO_RENDER_AVG_COST=%s bypass=%s",
        music_id, max_cost, MIN_DO_RENDER_AVG_COST, max_cost < MIN_DO_RENDER_AVG_COST,
    )
    if max_cost < MIN_DO_RENDER_AVG_COST:
        try:
            mp3_bytes = await asyncio.to_thread(_any_to_mp3, wav_raw)
            return {
                "status": "ok",
                "base64": base64.b64encode(mp3_bytes).decode("utf-8"),
                "bypass": True,
                "bypass_reason": f"max_do_render_avg_cost ({max_cost}) < threshold ({MIN_DO_RENDER_AVG_COST})",
            }
        except Exception as e:
            return {"status": "error", "error": f"Bypass audio conversion failed: {e}"}

    # 写入临时文件
    tmp_dir = tempfile.mkdtemp(prefix="pitchfix_")
    wav_path = os.path.join(tmp_dir, f"wav{sniff_audio_extension(wav_raw)}")
    out_path = os.path.join(tmp_dir, "output.wav")

    try:
        ref_path = await asyncio.to_thread(
            _materialize_reference,
            music_id,
            pathlib.Path(tmp_dir) / f"ref_{music_id}.m4a",
        )
        with open(wav_path, "wb") as f:
            f.write(wav_raw)

        # 构造 worker 请求（ref 为本地路径或缓存的任务级硬链接）
        worker_request = {
            **{k: v for k, v in request.items()
               if k not in ("music_id", "wav_wave_base64")},
            "ref_wave_path": ref_path,
            "wav_wave_path": wav_path,
            "out_wave_path": out_path,
        }

        result = await pool.submit(worker_request)

        # 将输出 WAV 转码为 MP3 并 base64 编码
        if result.get("status") == "ok" and os.path.exists(out_path):
            with open(out_path, "rb") as f:
                wav_bytes = f.read()

            mp3_bytes = convert_to_mp3(wav_bytes)
            result["base64"] = base64.b64encode(mp3_bytes).decode("utf-8")
        else:
            result["base64"] = None

        return result

    except subprocess.CalledProcessError as e:
        return {"status": "error", "error": f"ffmpeg conversion failed: {e.stderr.decode() if e.stderr else str(e)}"}
    except Exception as e:
        return {"status": "error", "error": str(e)}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
