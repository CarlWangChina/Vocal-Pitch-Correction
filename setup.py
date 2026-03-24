from setuptools import setup
from Cython.Build import cythonize
from pathlib import Path

# 只编译 pitchfix 目录下的 python 文件
py_files = []

for p in Path("pitchfix").glob("*.py"):
    name = p.name
    
    # 入口文件和测试文件不编译
    if name in [
        "f0_replace_server.py",
        "server.py",
        "test_client.py",
        "predict_client.py",
        "__init__.py"
    ]:
        continue
    
    py_files.append(str(p))

setup(
    name="pitchfix_cython",
    ext_modules=cythonize(
        py_files,
        compiler_directives={
            "language_level": 3,
            "boundscheck": False,
            "wraparound": False
        }
    ),
    zip_safe=False,
)