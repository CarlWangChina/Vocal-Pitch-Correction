#!/bin/bash

echo "清理 Cython 生成文件..."

# 删除 .c
find . -name "*.c" -delete

# 删除 .so
find . -name "*.so" -delete

# 删除 build 目录
rm -rf build

# 删除 __pycache__
find . -name "__pycache__" -type d -exec rm -rf {} +

echo "清理完成"