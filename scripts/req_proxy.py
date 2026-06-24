import os
import uuid
import json
import base64
import tempfile
import requests

from fastapi import FastAPI
from pydantic import BaseModel
from concurrent.futures import ThreadPoolExecutor
from typing import Optional


app = FastAPI()


class RenderRequest(BaseModel):

    ref_wave: str
    wav_wave: str

    sentences: list

    shift: int = 0
    samoye_only: bool = False
    f0_compare: str = "L1"
    available_note_ratio: float = 0.8
    time_shift: str = "seg"

    spk_wave_path: Optional[str] = None
    dtw_match: str = "whisper"


BACKEND_URLS = [
    "http://127.0.0.1:8000/render",
    "http://127.0.0.1:8001/render",
]


def save_base64_to_temp_file(data_base64, suffix):

    data = base64.b64decode(data_base64)

    tmp = tempfile.NamedTemporaryFile(
        delete=False,
        suffix=suffix
    )

    tmp.write(data)
    tmp.close()

    return tmp.name


def file_to_base64(path):

    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def call_backend(url, payload):

    resp = requests.post(
        url,
        json=payload,
        timeout=3600
    )

    resp.raise_for_status()

    return resp.json()


@app.post("/render")
async def render(req: RenderRequest):

    request_id = str(uuid.uuid4())

    ref_wave_path = None
    wav_wave_path = None

    try:

        # =====================================
        # base64 -> 临时文件
        # =====================================

        ref_wave_path = save_base64_to_temp_file(
            req.ref_wave,
            ".m4a"
        )

        wav_wave_path = save_base64_to_temp_file(
            req.wav_wave,
            ".wav"
        )

        # =====================================
        # 为两个后端准备不同输出文件
        # =====================================

        backend_payloads = []

        out_paths = []

        for i in range(len(BACKEND_URLS)):

            out_wave_path = tempfile.mktemp(
                suffix=f"_{i}.wav"
            )

            out_paths.append(out_wave_path)
            
            payload = req.model_dump()
            payload.update({
                "ref_wave_path": ref_wave_path,
                "wav_wave_path": wav_wave_path,
                "out_wave_path": out_wave_path,
                "ref_wave": None,
                "wav_wave": None,
            })

            backend_payloads.append(payload)

        # =====================================
        # 并发请求两个后端
        # =====================================

        with ThreadPoolExecutor(max_workers=2) as executor:

            futures = []

            for url, payload in zip(
                BACKEND_URLS,
                backend_payloads
            ):

                futures.append(
                    executor.submit(
                        call_backend,
                        url,
                        payload
                    )
                )

            backend_results = [
                future.result()
                for future in futures
            ]

        # =====================================
        # 读取输出 wav
        # =====================================

        out_wave_list = []

        for out_path in out_paths:

            out_wave_list.append(
                file_to_base64(out_path)
            )

        # =====================================
        # 返回结果
        # 默认以第一个后端结果为主
        # =====================================

        result_json = {}
        result_json["results"] = backend_results
        result_json["out_wave"] = out_wave_list

        return result_json

    finally:

        # =====================================
        # 清理文件
        # =====================================

        try:

            if ref_wave_path and os.path.exists(ref_wave_path):
                os.remove(ref_wave_path)

            if wav_wave_path and os.path.exists(wav_wave_path):
                os.remove(wav_wave_path)

        except:
            pass

        try:

            for path in out_paths:

                if os.path.exists(path):
                    os.remove(path)

        except:
            pass