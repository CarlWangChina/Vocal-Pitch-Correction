#!/usr/bin/env python3
"""Configured, validated voice_deal alignment for the pinned v11 pipeline."""

from __future__ import annotations

import asyncio
import contextlib
import errno
import fcntl
import hashlib
import json
import logging
import math
import os
import pathlib
import pickle
import shutil
import sqlite3
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from typing import Any


logger = logging.getLogger("v10_align")


class AlignmentError(RuntimeError):
    """An alignment failure that must retain the pre-alignment audio."""


class AlignmentDisabled(AlignmentError):
    pass


class AlignmentResourceError(AlignmentError):
    pass


class AlignmentValidationError(AlignmentError):
    pass


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "t", "yes", "y"}


def _gpu_lock_id_from_env(cuda_device_id: int) -> str:
    explicit = os.environ.get("ALIGN_GPU_LOCK_ID", "").strip()
    if explicit:
        return explicit
    visible = [
        item.strip()
        for item in os.environ.get(
            "CUDA_VISIBLE_DEVICES", ""
        ).split(",")
        if item.strip()
    ]
    if 0 <= cuda_device_id < len(visible):
        return visible[cuda_device_id]
    return str(cuda_device_id)


@dataclass(frozen=True)
class AlignmentConfig:
    enabled: bool
    rmvpe_model: pathlib.Path
    score_root: str
    music_score_root: str
    vocals_root: str
    resource_api_url: str
    timeout_seconds: float
    require_gpu: bool
    cuda_device_id: int
    require_score: bool
    cache_dir: pathlib.Path
    cache_max_bytes: int
    cache_min_free_bytes: int
    cache_lock_timeout_seconds: float
    gpu_lock_dir: pathlib.Path
    gpu_lock_id: str
    gpu_lock_timeout_seconds: float

    @classmethod
    def from_env(cls) -> "AlignmentConfig":
        return cls(
            enabled=_parse_bool(os.environ.get("ALIGN_ENABLED"), False),
            rmvpe_model=pathlib.Path(
                os.environ.get(
                    "ALIGN_RMVPE_MODEL",
                    "/data/nfs/resources/models/rmvpe.onnx",
                )
            ),
            score_root=os.environ.get(
                "ALIGN_SCORE_ROOT", "/data/nfs/audio_score_v3"
            ).rstrip("/"),
            music_score_root=os.environ.get(
                "ALIGN_MUSIC_SCORE_ROOT", "/data/nfs/music_score_pre"
            ).rstrip("/"),
            vocals_root=os.environ.get(
                "ALIGN_VOCALS_ROOT", "/data/nfs/vocals_2"
            ).rstrip("/"),
            resource_api_url=os.environ.get(
                "ALIGN_RESOURCE_API_URL", ""
            ).strip(),
            timeout_seconds=float(
                os.environ.get("ALIGN_TIMEOUT_SECONDS", "600")
            ),
            require_gpu=_parse_bool(
                os.environ.get("ALIGN_REQUIRE_GPU"), True
            ),
            cuda_device_id=int(
                os.environ.get("ALIGN_CUDA_DEVICE_ID", "0")
            ),
            require_score=_parse_bool(
                os.environ.get("ALIGN_REQUIRE_SCORE"), False
            ),
            cache_dir=pathlib.Path(
                os.environ.get(
                    "ALIGN_CACHE_DIR",
                    "/var/cache/v10-align",
                )
            ),
            cache_max_bytes=int(
                os.environ.get(
                    "ALIGN_CACHE_MAX_BYTES",
                    str(5 * 1024**3),
                )
            ),
            cache_min_free_bytes=int(
                os.environ.get(
                    "ALIGN_CACHE_MIN_FREE_BYTES",
                    str(1024**3),
                )
            ),
            cache_lock_timeout_seconds=float(
                os.environ.get(
                    "ALIGN_CACHE_LOCK_TIMEOUT_SECONDS",
                    "2",
                )
            ),
            gpu_lock_dir=pathlib.Path(
                os.environ.get(
                    "ALIGN_GPU_LOCK_DIR",
                    "/var/lock/v10-align",
                )
            ),
            gpu_lock_id=_gpu_lock_id_from_env(
                int(os.environ.get("ALIGN_CUDA_DEVICE_ID", "0"))
            ),
            gpu_lock_timeout_seconds=float(
                os.environ.get(
                    "ALIGN_GPU_LOCK_TIMEOUT_SECONDS",
                    "600",
                )
            ),
        )


@dataclass(frozen=True)
class AudioInfo:
    duration: float
    sample_rate: int
    channels: int


@dataclass(frozen=True)
class AlignmentResult:
    output_path: pathlib.Path
    delay_seconds: float
    elapsed_seconds: float
    provider: str
    reference_path: pathlib.Path
    score_path: pathlib.Path | None
    reference_cache_hit: bool = False


def _validate_music_id(music_id: str) -> str:
    value = str(music_id).strip()
    if not value or not value.isdecimal():
        raise AlignmentResourceError(
            f"music_id must be a non-empty decimal integer: {value!r}"
        )
    return value


def _resource_relative_path(music_id: str, suffix: str) -> str:
    value = _validate_music_id(music_id)
    if len(value) < 4:
        raise AlignmentResourceError(
            f"music_id must contain at least four digits: {value!r}"
        )
    return f"{value[:2]}/{value[2:4]}/{value}{suffix}"


def _safe_lock_id(value: str) -> str:
    safe = "".join(
        character
        if character.isalnum() or character in "._-"
        else "_"
        for character in value
    )
    return safe[:128] or "unknown"


def _is_http(value: str) -> bool:
    return urllib.parse.urlparse(value).scheme.lower() in {"http", "https"}


def _sign_resource_url(url: str) -> str:
    """Apply CDN URL-auth method A without changing cache keys or logs."""
    secret = os.environ.get("V10_RESOURCE_AUTH_SECRET", "").strip()
    if not secret:
        return url

    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme.lower() not in {"http", "https"}:
        return url

    auth_domain = os.environ.get(
        "V10_RESOURCE_AUTH_DOMAIN", ""
    ).strip().lower()
    if auth_domain and (parsed.hostname or "").lower() != auth_domain:
        return url

    path = parsed.path or "/"
    timestamp = int(time.time())
    rand = os.environ.get("V10_RESOURCE_AUTH_RAND", "rand")
    uid = os.environ.get("V10_RESOURCE_AUTH_UID", "imagex")
    sign_param = os.environ.get(
        "V10_RESOURCE_AUTH_SIGN_PARAM", "sign"
    ).strip() or "sign"
    sign_text = f"{path}-{timestamp}-{rand}-{uid}-{secret}"
    signature = hashlib.md5(sign_text.encode("utf-8")).hexdigest()
    sign_value = f"{timestamp}-{rand}-{uid}-{signature}"

    query = [
        (key, value)
        for key, value in urllib.parse.parse_qsl(
            parsed.query, keep_blank_values=True
        )
        if key != sign_param
    ]
    query.append((sign_param, sign_value))
    return urllib.parse.urlunsplit(
        parsed._replace(query=urllib.parse.urlencode(query))
    )


def _resource_fallback_url(url: str) -> str | None:
    """Map the configured CDN URL to its unsigned origin URL."""
    fallback_origin = os.environ.get(
        "V10_RESOURCE_FALLBACK_ORIGIN", ""
    ).strip()
    if not fallback_origin:
        return None

    parsed = urllib.parse.urlsplit(url)
    auth_domain = os.environ.get(
        "V10_RESOURCE_AUTH_DOMAIN", ""
    ).strip().lower()
    if (
        parsed.scheme.lower() not in {"http", "https"}
        or not auth_domain
        or (parsed.hostname or "").lower() != auth_domain
    ):
        return None

    if "://" not in fallback_origin:
        fallback_origin = f"https://{fallback_origin}"
    fallback = urllib.parse.urlsplit(fallback_origin)
    if (
        fallback.scheme.lower() not in {"http", "https"}
        or not fallback.netloc
    ):
        logger.warning(
            "resource fallback disabled: invalid origin=%r",
            fallback_origin,
        )
        return None

    sign_param = os.environ.get(
        "V10_RESOURCE_AUTH_SIGN_PARAM", "sign"
    ).strip() or "sign"
    query = [
        (key, value)
        for key, value in urllib.parse.parse_qsl(
            parsed.query, keep_blank_values=True
        )
        if key != sign_param
    ]
    return urllib.parse.urlunsplit(
        (
            fallback.scheme,
            fallback.netloc,
            parsed.path or "/",
            urllib.parse.urlencode(query),
            "",
        )
    )


def _should_fallback_resource_download(exc: Exception) -> bool:
    """Only mask CDN availability failures, never auth or missing data."""
    if isinstance(exc, urllib.error.HTTPError):
        return 500 <= exc.code < 600
    return isinstance(
        exc,
        (
            urllib.error.URLError,
            TimeoutError,
            ConnectionError,
        ),
    )


def _primary_resource_timeout(timeout_seconds: float) -> float:
    raw_value = os.environ.get(
        "V10_RESOURCE_PRIMARY_TIMEOUT_SECONDS", "20"
    ).strip()
    try:
        configured = float(raw_value)
    except ValueError:
        logger.warning(
            "invalid V10_RESOURCE_PRIMARY_TIMEOUT_SECONDS=%r; "
            "using task timeout",
            raw_value,
        )
        return timeout_seconds
    if configured <= 0:
        return timeout_seconds
    return min(timeout_seconds, configured)


def _download_to_temporary(
    request_url: str,
    temporary: pathlib.Path,
    timeout_seconds: float,
) -> None:
    request = urllib.request.Request(
        request_url,
        headers={"User-Agent": "v10-align/1.0"},
    )
    with urllib.request.urlopen(
        request, timeout=timeout_seconds
    ) as response, temporary.open("wb") as output:
        shutil.copyfileobj(response, output, length=512 * 1024)


def _is_inside(path: pathlib.Path, directory: pathlib.Path) -> bool:
    try:
        path.resolve().relative_to(directory.resolve())
        return True
    except ValueError:
        return False


def _download_atomic(
    url: str,
    destination: pathlib.Path,
    timeout_seconds: float,
) -> pathlib.Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        f".{destination.name}.{uuid.uuid4().hex}.part"
    )
    fallback_url = _resource_fallback_url(url)
    primary_timeout = (
        _primary_resource_timeout(timeout_seconds)
        if fallback_url
        else timeout_seconds
    )
    started = time.monotonic()
    try:
        try:
            _download_to_temporary(
                _sign_resource_url(url),
                temporary,
                primary_timeout,
            )
        except Exception as primary_exc:
            temporary.unlink(missing_ok=True)
            if (
                not fallback_url
                or not _should_fallback_resource_download(primary_exc)
            ):
                raise
            logger.warning(
                "resource CDN unavailable; falling back to origin "
                "url=%s fallback_url=%s primary_timeout=%.1fs "
                "reason=%s: %s",
                url,
                fallback_url,
                primary_timeout,
                type(primary_exc).__name__,
                primary_exc,
            )
            try:
                _download_to_temporary(
                    fallback_url,
                    temporary,
                    timeout_seconds,
                )
            except Exception as fallback_exc:
                raise AlignmentResourceError(
                    "failed to download alignment resource "
                    f"{url}: primary_error={primary_exc}; "
                    f"fallback_url={fallback_url}; "
                    f"fallback_error={fallback_exc}"
                ) from fallback_exc
            logger.info(
                "resource origin fallback succeeded url=%s "
                "fallback_url=%s elapsed=%.3fs",
                url,
                fallback_url,
                time.monotonic() - started,
            )
        if not temporary.is_file() or temporary.stat().st_size <= 0:
            raise AlignmentResourceError(
                f"downloaded resource is empty: {url}"
            )
        temporary.replace(destination)
        return destination
    except AlignmentResourceError:
        raise
    except Exception as exc:
        raise AlignmentResourceError(
            f"failed to download alignment resource {url}: {exc}"
        ) from exc
    finally:
        temporary.unlink(missing_ok=True)


@contextlib.contextmanager
def _bounded_file_lock(
    lock_path: pathlib.Path,
    timeout_seconds: float,
):
    """Acquire an inter-process lock with a hard deadline."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    stream = lock_path.open("a+b")
    deadline = time.monotonic() + max(timeout_seconds, 0)
    acquired = False
    try:
        while True:
            try:
                fcntl.flock(
                    stream.fileno(),
                    fcntl.LOCK_EX | fcntl.LOCK_NB,
                )
                acquired = True
                break
            except OSError as exc:
                if exc.errno not in {
                    errno.EACCES,
                    errno.EAGAIN,
                }:
                    raise
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"timed out acquiring lock {lock_path} "
                        f"after {timeout_seconds:g}s"
                    ) from exc
                time.sleep(0.05)
        yield
    finally:
        if acquired:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        stream.close()


class AlignmentResourceCache:
    """Best-effort LFU cache that never waits indefinitely."""

    def __init__(
        self,
        root: pathlib.Path,
        max_bytes: int,
        min_free_bytes: int,
        lock_timeout_seconds: float,
    ) -> None:
        self.root = root.resolve()
        self.max_bytes = max(0, max_bytes)
        self.min_free_bytes = max(0, min_free_bytes)
        self.lock_timeout_seconds = max(
            0, lock_timeout_seconds
        )
        self.files_dir = self.root / "files"
        self.locks_dir = self.root / "locks"
        self.database_path = self.root / "metadata.sqlite3"

    def _initialize(self) -> None:
        self.files_dir.mkdir(parents=True, exist_ok=True)
        self.locks_dir.mkdir(parents=True, exist_ok=True)
        connection = self._connect()
        try:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS resources (
                    cache_key TEXT PRIMARY KEY,
                    url TEXT NOT NULL,
                    relative_path TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    hit_count INTEGER NOT NULL,
                    last_access REAL NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            connection.commit()
        finally:
            connection.close()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self.database_path,
            timeout=max(
                min(self.lock_timeout_seconds, 1.0),
                0.05,
            ),
        )
        connection.execute("PRAGMA busy_timeout=1000")
        return connection

    @staticmethod
    def _cache_key(url: str) -> str:
        return hashlib.sha256(url.encode("utf-8")).hexdigest()

    @staticmethod
    def _safe_suffix(url: str) -> str:
        suffix = pathlib.Path(
            urllib.parse.urlparse(url).path
        ).suffix.lower()
        if (
            suffix
            and len(suffix) <= 10
            and suffix[1:].isalnum()
        ):
            return suffix
        return ".bin"

    def _lock_path(self, cache_key: str) -> pathlib.Path:
        return self.locks_dir / f"{cache_key}.lock"

    def _cached_path(
        self,
        cache_key: str,
        suffix: str,
    ) -> pathlib.Path:
        return self.files_dir / f"{cache_key}{suffix}"

    def _materialize(
        self,
        source: pathlib.Path,
        destination: pathlib.Path,
    ) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(
            f".{destination.name}.{uuid.uuid4().hex}.part"
        )
        try:
            try:
                os.link(source, temporary)
            except OSError:
                shutil.copy2(source, temporary)
            if temporary.stat().st_size <= 0:
                raise AlignmentResourceError(
                    f"cached resource is empty: {source}"
                )
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)

    def _lookup(
        self,
        connection: sqlite3.Connection,
        cache_key: str,
    ) -> pathlib.Path | None:
        row = connection.execute(
            """
            SELECT relative_path, size_bytes
            FROM resources
            WHERE cache_key = ?
            """,
            (cache_key,),
        ).fetchone()
        if row is None:
            return None
        path = self.root / row[0]
        if (
            not path.is_file()
            or path.stat().st_size != int(row[1])
            or path.stat().st_size <= 0
        ):
            connection.execute(
                "DELETE FROM resources WHERE cache_key = ?",
                (cache_key,),
            )
            connection.commit()
            return None
        connection.execute(
            """
            UPDATE resources
            SET hit_count = hit_count + 1, last_access = ?
            WHERE cache_key = ?
            """,
            (time.time(), cache_key),
        )
        connection.commit()
        return path

    def _evict(
        self,
        connection: sqlite3.Connection,
        protected_key: str,
    ) -> list[pathlib.Path]:
        evicted: list[pathlib.Path] = []
        total = int(
            connection.execute(
                "SELECT COALESCE(SUM(size_bytes), 0) FROM resources"
            ).fetchone()[0]
        )
        free_bytes = shutil.disk_usage(self.root).free
        effective_limit = min(
            self.max_bytes,
            max(
                0,
                total + free_bytes - self.min_free_bytes,
            ),
        )
        if total <= effective_limit:
            return evicted
        rows = connection.execute(
            """
            SELECT cache_key, relative_path, size_bytes
            FROM resources
            WHERE cache_key != ?
            ORDER BY hit_count ASC, last_access ASC, created_at ASC
            """,
            (protected_key,),
        ).fetchall()
        for cache_key, relative_path, size_bytes in rows:
            if total <= effective_limit:
                break
            lock_stream = self._lock_path(cache_key).open("a+b")
            try:
                try:
                    fcntl.flock(
                        lock_stream.fileno(),
                        fcntl.LOCK_EX | fcntl.LOCK_NB,
                    )
                except OSError as exc:
                    if exc.errno in {
                        errno.EACCES,
                        errno.EAGAIN,
                    }:
                        continue
                    raise
                path = self.root / relative_path
                try:
                    # A hard-linked task copy means the entry is active.
                    if path.exists() and path.stat().st_nlink > 1:
                        continue
                    path.unlink(missing_ok=True)
                    connection.execute(
                        "DELETE FROM resources WHERE cache_key = ?",
                        (cache_key,),
                    )
                    total -= int(size_bytes)
                    evicted.append(path)
                finally:
                    fcntl.flock(
                        lock_stream.fileno(),
                        fcntl.LOCK_UN,
                    )
            finally:
                lock_stream.close()
        connection.commit()
        return evicted

    def fetch_to(
        self,
        url: str,
        destination: pathlib.Path,
        timeout_seconds: float,
    ) -> tuple[pathlib.Path, bool, list[pathlib.Path]]:
        """Materialize a cached resource or duplicate-download on contention."""
        if self.max_bytes <= 0:
            return (
                _download_atomic(
                    url,
                    destination,
                    timeout_seconds,
                ),
                False,
                [],
            )
        try:
            self._initialize()
        except (OSError, sqlite3.Error) as exc:
            logger.warning(
                "alignment cache unavailable url=%s reason=%s: %s",
                url,
                type(exc).__name__,
                exc,
            )
            return (
                _download_atomic(
                    url,
                    destination,
                    timeout_seconds,
                ),
                False,
                [],
            )
        cache_key = self._cache_key(url)
        suffix = self._safe_suffix(url)
        try:
            with _bounded_file_lock(
                self._lock_path(cache_key),
                self.lock_timeout_seconds,
            ):
                connection = self._connect()
                try:
                    cached = self._lookup(
                        connection,
                        cache_key,
                    )
                    hit = cached is not None
                    if cached is None:
                        cached = self._cached_path(
                            cache_key,
                            suffix,
                        )
                        _download_atomic(
                            url,
                            cached,
                            timeout_seconds,
                        )
                        size_bytes = cached.stat().st_size
                        if size_bytes > self.max_bytes:
                            self._materialize(
                                cached,
                                destination,
                            )
                            cached.unlink(missing_ok=True)
                            return destination, False, []
                        now = time.time()
                        connection.execute(
                            """
                            INSERT OR REPLACE INTO resources (
                                cache_key, url, relative_path,
                                size_bytes, hit_count,
                                last_access, created_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                cache_key,
                                url,
                                str(cached.relative_to(self.root)),
                                size_bytes,
                                1,
                                now,
                                now,
                            ),
                        )
                        connection.commit()
                    self._materialize(
                        cached,
                        destination,
                    )
                    evicted = self._evict(
                        connection,
                        cache_key,
                    )
                    return destination, hit, evicted
                finally:
                    connection.close()
        except (
            TimeoutError,
            sqlite3.Error,
            OSError,
        ) as exc:
            logger.warning(
                "alignment cache bypass url=%s reason=%s: %s",
                url,
                type(exc).__name__,
                exc,
            )
            return (
                _download_atomic(
                    url,
                    destination,
                    timeout_seconds,
                ),
                False,
                [],
            )


def _resolve_vocal(
    config: AlignmentConfig,
    music_id: str,
    alignment_dir: pathlib.Path,
    cache: AlignmentResourceCache,
) -> tuple[pathlib.Path, bool]:
    relative = _resource_relative_path(music_id, ".m4a")
    if _is_http(config.vocals_root):
        url = f"{config.vocals_root}/{relative}"
        path, hit, evicted = cache.fetch_to(
            url,
            alignment_dir / f"reference_{music_id}.m4a",
            config.timeout_seconds,
        )
        logger.info(
            "alignment reference ready music_id=%s cache_hit=%s "
            "evicted=%s path=%s",
            music_id,
            hit,
            len(evicted),
            path,
        )
        return path, hit
    path = pathlib.Path(config.vocals_root) / relative
    if not path.is_file() or path.stat().st_size <= 0:
        raise AlignmentResourceError(
            f"reference vocal is missing or empty: {path}"
        )
    return path.resolve(), False


def _api_score_resource(
    config: AlignmentConfig,
    music_id: str,
    resource_type: int,
    alignment_dir: pathlib.Path,
    cache: AlignmentResourceCache,
) -> pathlib.Path | None:
    if not config.resource_api_url:
        return None
    separator = "&" if "?" in config.resource_api_url else "?"
    url = (
        f"{config.resource_api_url}{separator}"
        + urllib.parse.urlencode(
            {"file_id": music_id, "type": resource_type}
        )
    )
    try:
        with urllib.request.urlopen(
            url, timeout=config.timeout_seconds
        ) as response:
            payload = json.loads(response.read().decode("utf-8"))
        value = payload.get("data")
        if isinstance(value, dict):
            value = value.get("url") or value.get("path")
        if not isinstance(value, str) or not value.strip():
            return None
        value = value.strip()
        if _is_http(value):
            path, _hit, _evicted = cache.fetch_to(
                value,
                alignment_dir / f"score_{music_id}_{resource_type}.pkl",
                config.timeout_seconds,
            )
            return path
        path = pathlib.Path(value)
        if path.is_file() and path.stat().st_size > 0:
            return path.resolve()
    except Exception as exc:
        logger.warning(
            "score resource API failed for music_id=%s type=%s: %s",
            music_id,
            resource_type,
            exc,
        )
    return None


def _validate_score_file(path: pathlib.Path) -> None:
    """Prove a configured legacy score is readable; beat_align does not use it."""
    import lzma

    try:
        with lzma.open(path, "rb") as stream:
            pickle.load(stream)
    except Exception as exc:
        raise AlignmentResourceError(
            f"score file is unreadable: {path}: {exc}"
        ) from exc


def _resolve_score(
    config: AlignmentConfig,
    music_id: str,
    alignment_dir: pathlib.Path,
    cache: AlignmentResourceCache,
) -> pathlib.Path | None:
    candidates = (
        (config.score_root, 12),
        (config.music_score_root, 5),
    )
    relative = _resource_relative_path(music_id, ".pkl")
    for root, resource_type in candidates:
        if root:
            if _is_http(root):
                try:
                    path, _hit, _evicted = cache.fetch_to(
                        f"{root}/{relative}",
                        alignment_dir
                        / f"score_{music_id}_{resource_type}.pkl",
                        config.timeout_seconds,
                    )
                    _validate_score_file(path)
                    return path
                except AlignmentResourceError:
                    pass
            else:
                path = pathlib.Path(root) / relative
                if path.is_file() and path.stat().st_size > 0:
                    _validate_score_file(path)
                    return path.resolve()
        path = _api_score_resource(
            config,
            music_id,
            resource_type,
            alignment_dir,
            cache,
        )
        if path is not None:
            _validate_score_file(path)
            return path
    if config.require_score:
        raise AlignmentResourceError(
            "score is required but unavailable under "
            f"{config.score_root!r}, {config.music_score_root!r}, "
            f"or API {config.resource_api_url!r} for music_id={music_id}"
        )
    return None


def probe_audio(path: pathlib.Path) -> AudioInfo:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=sample_rate,channels:format=duration",
        "-of",
        "json",
        str(path),
    ]
    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=120,
        check=False,
    )
    if result.returncode != 0:
        raise AlignmentValidationError(
            f"ffprobe could not decode {path}: {result.stderr[-1000:]}"
        )
    try:
        payload = json.loads(result.stdout)
        stream = payload["streams"][0]
        duration = float(payload["format"]["duration"])
        sample_rate = int(stream["sample_rate"])
        channels = int(stream["channels"])
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise AlignmentValidationError(
            f"ffprobe returned incomplete audio metadata for {path}"
        ) from exc
    if (
        not math.isfinite(duration)
        or duration <= 0
        or sample_rate <= 0
        or channels <= 0
    ):
        raise AlignmentValidationError(
            f"invalid audio metadata for {path}: "
            f"duration={duration}, sample_rate={sample_rate}, "
            f"channels={channels}"
        )
    return AudioInfo(duration, sample_rate, channels)


def _validate_finite_samples(path: pathlib.Path) -> None:
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-map",
        "0:a:0",
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "pipe:1",
    ]
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert process.stdout is not None
    remainder = b""
    try:
        while True:
            chunk = process.stdout.read(1024 * 1024)
            if not chunk:
                break
            data = remainder + chunk
            usable = len(data) - (len(data) % 4)
            remainder = data[usable:]
            if usable:
                import array

                values = array.array("f")
                values.frombytes(data[:usable])
                if any(not math.isfinite(value) for value in values):
                    process.kill()
                    raise AlignmentValidationError(
                        f"audio contains NaN or Inf samples: {path}"
                    )
        stderr = process.stderr.read() if process.stderr is not None else b""
        return_code = process.wait(timeout=120)
        if return_code != 0 or remainder:
            raise AlignmentValidationError(
                f"ffmpeg full decode failed for {path}: "
                f"{stderr.decode(errors='ignore')[-1000:]}"
            )
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        if process.stdout is not None:
            process.stdout.close()
        if process.stderr is not None:
            process.stderr.close()


def validate_alignment_output(
    output_path: pathlib.Path,
    input_info: AudioInfo,
    task_dir: pathlib.Path,
) -> AudioInfo:
    if not _is_inside(output_path, task_dir):
        raise AlignmentValidationError(
            f"alignment output escaped task directory: {output_path}"
        )
    if (
        not output_path.is_file()
        or output_path.stat().st_size <= 0
    ):
        raise AlignmentValidationError(
            f"alignment output is missing or empty: {output_path}"
        )
    output_info = probe_audio(output_path)
    if output_info.sample_rate <= 0 or output_info.channels not in {1, 2}:
        raise AlignmentValidationError(
            "alignment output format is not accepted by final FFmpeg: "
            f"{output_info}"
        )
    tolerance = max(0.1, input_info.duration * 0.01)
    if abs(output_info.duration - input_info.duration) > tolerance:
        raise AlignmentValidationError(
            "alignment output duration is unreasonable: "
            f"input={input_info.duration:.6f}s, "
            f"output={output_info.duration:.6f}s, "
            f"tolerance={tolerance:.6f}s"
        )
    _validate_finite_samples(output_path)
    return output_info


_model_cache: dict[tuple[int, str, int, bool], Any] = {}
_model_lock = threading.Lock()


def _create_master(legacy: Any, config: AlignmentConfig) -> Any:
    model_path = config.rmvpe_model.resolve()
    if not model_path.is_file() or model_path.stat().st_size <= 0:
        raise AlignmentResourceError(
            f"RMVPE model is missing or empty: {model_path}"
        )

    class ConfiguredVoiceDealMaster(legacy.VoiceDealMaster):
        def __init__(self) -> None:
            session_options = legacy.ort.SessionOptions()
            session_options.intra_op_num_threads = 1
            session_options.inter_op_num_threads = 1
            providers: list[Any] = [
                (
                    "CUDAExecutionProvider",
                    {"device_id": str(config.cuda_device_id)},
                )
            ]
            if not config.require_gpu:
                providers.append("CPUExecutionProvider")
            self.ort_session = legacy.ort.InferenceSession(
                str(model_path),
                providers=providers,
                sess_options=session_options,
            )
            self.actual_providers = self.ort_session.get_providers()
            if (
                config.require_gpu
                and (
                    not self.actual_providers
                    or self.actual_providers[0] != "CUDAExecutionProvider"
                )
            ):
                raise AlignmentResourceError(
                    "RMVPE CUDA provider is required but the session loaded "
                    f"{self.actual_providers!r}"
                )
            np = legacy.np
            self.cents_mapping = np.pad(
                20 * np.arange(360) + 1997.3794084376191,
                (4, 4),
            )
            self.mel_basis = legacy.csr_matrix(
                legacy.librosa.filters.mel(
                    sr=16000,
                    n_fft=1024,
                    n_mels=128,
                    fmin=30,
                    fmax=8000,
                    htk=True,
                )
            )
            self.feel_nearby_kerner = (
                1
                / (4 * np.sqrt(2 * np.pi))
                * np.exp(
                    -0.5
                    * (
                        (
                            np.linspace(
                                -12 * 16,
                                12 * 16,
                                12 * 16 * 2,
                            )
                            / 4
                        )
                        ** 2
                    )
                )
            )[192 - 48 : 192 + 48]
            self.denomitor = (
                np.array(
                    [[3], [5], [7], [9]],
                    np.int16,
                )
                + 2
            )
            self.pitch_over_tone_spec_position = np.array(
                [
                    np.round(
                        (16.35 * 2 ** (index / 192))
                        * 2048
                        / 22050
                        * np.arange(1, 31)
                    ).astype(int)
                    for index in range(0, 1344)
                ]
            )
            self.band_index = {"signal_band": {}, "gap_band": {}}
            bins = np.arange(2049)
            for pitch in range(1, 1344):
                overtone_centers = (
                    np.arange(1, 10)
                    * 2 ** (pitch / 2**4 / 12)
                    * 16.35
                    / 22050
                    * 2048
                )
                gap_centers = [overtone_centers[0] / 2] + list(
                    overtone_centers + overtone_centers[0] / 2
                )
                width = np.round(
                    overtone_centers[0] * 0.3
                ).astype(int)
                signal_band = [
                    list(
                        bins[
                            int(center)
                            - width // 2 : int(center)
                            - width // 2
                            + width
                            + 1
                        ]
                    )
                    for center in overtone_centers
                ]
                expected = len(signal_band[0])
                signal_band = [
                    item for item in signal_band
                    if len(item) == expected
                ]
                gap_band = [
                    list(
                        bins[
                            max(int(center) - width, 1) :
                            max(int(center) - width, 1) + 2 * width
                        ]
                    )
                    for center in gap_centers
                ]
                expected = len(gap_band[0])
                gap_band = [
                    item for item in gap_band
                    if len(item) == expected
                ]
                self.band_index["signal_band"][pitch] = signal_band
                self.band_index["gap_band"][pitch] = gap_band

    return ConfiguredVoiceDealMaster()


def _create_processor(
    legacy: Any,
    model: Any,
    music_id: int,
    reference_path: pathlib.Path,
) -> Any:
    class ConfiguredVoiceDealProcessor(legacy.VoiceDealProcessor):
        def org_preprocess_online(self) -> None:
            self.org_wav = legacy.librosa.load(
                str(reference_path), sr=44100
            )[0]
            self.org_wav_160000 = legacy.librosa.load(
                str(reference_path), sr=16000
            )[0]
            self.org_spec = self.model.to_fft(
                self.org_wav,
                hop_size=441,
                window_size=4096,
            )
            self.org_Band_dynamics = (
                self.model.spec_to_band_dynamics(
                    self.org_spec,
                    44100,
                    4096,
                )
            )
            self.org_pitch = legacy.np.zeros(len(self.org_spec))
            org_pitch = self.model.to_rmvpe_pitch(
                self.org_wav_160000
            )
            self.l = min(len(org_pitch), len(self.org_spec))
            self.org_pitch[: self.l] = org_pitch[: self.l]
            self.org_Overtone_dynamics = (
                self.model.spec_to_overtone_dynamics(
                    self.org_spec,
                    self.org_pitch,
                    self.model.band_index,
                )[0]
            )
            self.org_rmss = self.model.to_rmss(
                self.org_wav,
                hop_size=441,
                window_size=1024,
            )
            self.org_db = 20 * legacy.np.log10(
                self.org_rmss + 0.01
            )
            self.org_tempo = 40
            db_track = self.model.to_db_normed_Track(
                self.org_wav
            )
            analysis = self.model.setences_analysis(
                un_saliance=(
                    [0]
                    + list(legacy.np.where(db_track > 0)[0])
                    + [len(db_track)]
                ),
                interval_bar=30,
            )
            self.org_lyrics = [
                {
                    "s_time": item["s"] / 100,
                    "e_time": item["e"] / 100,
                    "content": "",
                    "total_duration": item["duration"] / 100,
                    "word_duarations": [],
                }
                for item in analysis["Setences"]
                if item["duration"] > 30
            ]
            if not self.org_lyrics:
                raise AlignmentValidationError(
                    "reference vocal contains no usable voiced intervals"
                )
            self.score_points = self.model.score_point_analysis(
                self.org_lyrics
            )
            self.Scoring_interval_division()
            self.file_lyric = False

    return ConfiguredVoiceDealProcessor(model, music_id)


def _align_sync(
    legacy: Any,
    config: AlignmentConfig,
    music_id: str,
    input_path: pathlib.Path,
    task_dir: pathlib.Path,
) -> AlignmentResult:
    started = time.monotonic()
    if not config.enabled:
        raise AlignmentDisabled("alignment is disabled by ALIGN_ENABLED")
    value = _validate_music_id(music_id)
    task_dir = task_dir.resolve()
    input_path = input_path.resolve()
    if not _is_inside(input_path, task_dir):
        raise AlignmentValidationError(
            f"alignment input is outside task directory: {input_path}"
        )
    alignment_dir = task_dir / "align"
    alignment_dir.mkdir(parents=True, exist_ok=True)
    cache = AlignmentResourceCache(
        config.cache_dir,
        config.cache_max_bytes,
        config.cache_min_free_bytes,
        config.cache_lock_timeout_seconds,
    )
    reference_path, reference_cache_hit = _resolve_vocal(
        config,
        value,
        alignment_dir,
        cache,
    )
    score_path = _resolve_score(
        config,
        value,
        alignment_dir,
        cache,
    )
    input_info = probe_audio(input_path)
    output_path = alignment_dir / "vocals_aligned.wav"
    temporary = alignment_dir / (
        f".vocals_aligned.{uuid.uuid4().hex}.part.wav"
    )
    cache_key = (
        id(legacy),
        str(config.rmvpe_model.resolve()),
        config.cuda_device_id,
        config.require_gpu,
    )
    try:
        gpu_lock_path = config.gpu_lock_dir / (
            "gpu-"
            + _safe_lock_id(config.gpu_lock_id)
            + ".lock"
        )
        try:
            with _bounded_file_lock(
                gpu_lock_path,
                config.gpu_lock_timeout_seconds,
            ):
                acquired = _model_lock.acquire(
                    timeout=max(
                        config.gpu_lock_timeout_seconds,
                        0,
                    )
                )
                if not acquired:
                    raise AlignmentError(
                        "timed out acquiring in-process RMVPE lock "
                        f"after {config.gpu_lock_timeout_seconds:g}s"
                    )
                try:
                    model = _model_cache.get(cache_key)
                    if model is None:
                        model = _create_master(legacy, config)
                        _model_cache[cache_key] = model
                        logger.info(
                            "RMVPE loaded model=%s providers=%s "
                            "gpu_lock_id=%s",
                            config.rmvpe_model,
                            model.actual_providers,
                            config.gpu_lock_id,
                        )
                    processor = _create_processor(
                        legacy,
                        model,
                        int(value),
                        reference_path,
                    )
                    processor.org_preprocess_online()
                    client_wav = legacy.estd.MonoLoader(
                        filename=str(input_path),
                        sampleRate=44100,
                    )()
                    aligned_wav, delay = processor.beat_align(
                        client_wav
                    )
                finally:
                    _model_lock.release()
        except TimeoutError as exc:
            raise AlignmentError(
                "timed out waiting for RMVPE GPU lock "
                f"id={config.gpu_lock_id!r} after "
                f"{config.gpu_lock_timeout_seconds:g}s"
            ) from exc
        aligned_wav = legacy.np.asarray(aligned_wav)
        if aligned_wav.size == 0 or not legacy.np.isfinite(
            aligned_wav
        ).all():
            raise AlignmentValidationError(
                "beat_align returned empty, NaN, or Inf samples"
            )
        delay = float(delay)
        if not math.isfinite(delay):
            raise AlignmentValidationError(
                f"beat_align returned invalid delay: {delay}"
            )
        legacy.estd.MonoWriter(
            filename=str(temporary),
            sampleRate=44100,
        )(aligned_wav)
        validate_alignment_output(
            temporary,
            input_info,
            task_dir,
        )
        temporary.replace(output_path)
        validate_alignment_output(
            output_path,
            input_info,
            task_dir,
        )
        return AlignmentResult(
            output_path=output_path,
            delay_seconds=delay,
            elapsed_seconds=time.monotonic() - started,
            provider=model.actual_providers[0],
            reference_path=reference_path,
            score_path=score_path,
            reference_cache_hit=reference_cache_hit,
        )
    finally:
        temporary.unlink(missing_ok=True)


async def align_audio(
    legacy: Any,
    config: AlignmentConfig,
    music_id: str,
    input_path: pathlib.Path,
    task_dir: pathlib.Path,
) -> AlignmentResult:
    """Run all blocking resource, RMVPE, beat_align, and validation work off-loop."""
    return await asyncio.to_thread(
        _align_sync,
        legacy,
        config,
        music_id,
        input_path,
        task_dir,
    )


def clear_model_cache() -> None:
    """Test and controlled-reload helper."""
    with _model_lock:
        _model_cache.clear()
