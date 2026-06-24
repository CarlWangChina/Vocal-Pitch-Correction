#!/usr/bin/env python3
"""
F0 replace server 启动包装脚本。
用法示例：
    python run_f0_replace_server.py --host 0.0.0.0 --port 8000 --gpu_ids 0 1
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    parser = argparse.ArgumentParser(description="F0 replace server launcher")
    parser.add_argument(
        "--gpu_ids",
        type=int,
        nargs="+",
        default=[0, 1, 2, 3],
        help="GPU ids to use (default: 0 1 2 3)",
    )
    parser.add_argument("--host", default="0.0.0.0", help="host to bind")
    parser.add_argument("--port", type=int, default=8000, help="port to bind")
    args, remaining = parser.parse_known_args()

    # 把 gpu_ids 通过环境变量传给应用模块
    os.environ["GPU_IDS"] = ",".join(map(str, args.gpu_ids))

    import uvicorn

    uvicorn.run(
        "pitchfix.f0_replace_server:app",
        host=args.host,
        port=args.port,
        # 其余 uvicorn 原生参数继续透传
        **parse_uvicorn_kwargs(remaining),
    )


def parse_uvicorn_kwargs(remaining):
    """把剩余命令行参数简单转成 uvicorn.run 的 kwargs。"""
    kwargs = {}
    i = 0
    while i < len(remaining):
        arg = remaining[i]
        if not arg.startswith("--"):
            i += 1
            continue
        key = arg[2:].replace("-", "_")
        if i + 1 < len(remaining) and not remaining[i + 1].startswith("-"):
            value = remaining[i + 1]
            i += 2
        else:
            value = True
            i += 1
        kwargs[key] = cast_value(value)
    return kwargs


def cast_value(value):
    if isinstance(value, bool):
        return value
    if value.lower() == "true":
        return True
    if value.lower() == "false":
        return False
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    return value


if __name__ == "__main__":
    main()
