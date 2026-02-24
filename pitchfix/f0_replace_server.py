from fastapi import FastAPI
import asyncio
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from f0_replace_worker import WorkerPool

app = FastAPI()

# 8 个 GPU 例子（可以重复使用同一个 GPU，如果你只有1个）
gpu_ids = [0,1,2,3]
pool = WorkerPool(gpu_ids)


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

    result = await pool.submit(request)

    return result