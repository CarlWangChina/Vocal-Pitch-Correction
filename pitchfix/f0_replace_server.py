from fastapi import FastAPI
import asyncio
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from f0_replace_worker import WorkerPool

app = FastAPI()

# 默认 GPU 列表；可通过环境变量 GPU_IDS 覆盖，多个 id 用逗号分隔，例如 GPU_IDS=0,1
_gpu_ids = [0, 1, 2, 3]
_env_gpu_ids = os.environ.get("GPU_IDS")
if _env_gpu_ids:
    _gpu_ids = [int(x.strip()) for x in _env_gpu_ids.split(",") if x.strip()]

# 当直接用 python 启动本文件时，也支持 --gpu_ids 命令行参数
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="F0 replace server")
    parser.add_argument(
        "--gpu_ids",
        type=int,
        nargs="+",
        default=_gpu_ids,
        help="GPU ids to use (default: 0 1 2 3, or from env GPU_IDS)",
    )
    parser.add_argument("--host", default="0.0.0.0", help="host to bind")
    parser.add_argument("--port", type=int, default=8000, help="port to bind")
    args = parser.parse_args()
    _gpu_ids = args.gpu_ids

# 8 个 GPU 例子（可以重复使用同一个 GPU，如果你只有1个）
gpu_ids = _gpu_ids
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


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)
