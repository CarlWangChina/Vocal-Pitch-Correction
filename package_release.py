import os
import shutil
from pathlib import Path

# 项目源目录
SRC = Path(".")

# 输出目录
DST = Path("release_build_out")

# 要复制的主目录
TARGET_DIRS = ["pitchfix", "samoye"]

# 忽略的文件
IGNORE_FILES = {
    "__pycache__",
    "build",
    ".git",
    ".idea",
    ".vscode"
}

def copy_module_file(src_file, dst_file):

    base = src_file.with_suffix("")
    so_files = list(src_file.parent.glob(base.name + ".cpython-*.so"))

    # 如果存在编译好的 .so → 只复制 .so
    if so_files:
        shutil.copy2(so_files[0], dst_file.with_suffix(".cpython-310-x86_64-linux-gnu.so"))

    # 如果没有 .so → 才复制 .py
    else:
        shutil.copy2(src_file, dst_file)


def copy_tree(src_dir, dst_dir):
    for item in src_dir.iterdir():

        if item.name in IGNORE_FILES:
            continue

        dst_item = dst_dir / item.name

        # 目录
        if item.is_dir():
            dst_item.mkdir(parents=True, exist_ok=True)
            copy_tree(item, dst_item)

        # python 文件
        elif item.suffix == ".py":
            copy_module_file(item, dst_item)
        elif item.suffix == ".py":
            copy_module_file(item, dst_item)

        elif item.suffix in [".c", ".so"]:
            continue
        # 其他文件（模型 / 配置 / yaml / pt / json）
        else:
            shutil.copy2(item, dst_item)


def main():

    # 删除旧版本
    if DST.exists():
        shutil.rmtree(DST)

    DST.mkdir()

    # 复制指定目录
    for folder in TARGET_DIRS:
        src = SRC / folder
        dst = DST / folder
        dst.mkdir(parents=True)
        copy_tree(src, dst)

    # 复制入口文件
    entry_files = [
        "f0_replace_server.py",
        "requirements.txt"
    ]

    for f in entry_files:
        if Path(f).exists():
            shutil.copy2(f, DST / f)

    print("发布版本已生成：", DST)


if __name__ == "__main__":
    main()