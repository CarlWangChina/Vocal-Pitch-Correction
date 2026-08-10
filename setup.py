from setuptools import setup, Extension
from Cython.Build import cythonize
from pathlib import Path
import numpy

modules = []

# ========= 自动检测 dataclass 文件 =========

def contains_dataclass(file):
    text = file.read_text(encoding="utf-8", errors="ignore")
    return "@dataclass" in text

# ========= 编译 pitchfix =========

exclude_pitchfix = {
    "f0_replace_server.py",
    "server.py",
    "test_client.py",
    "predict_client.py",
    "align_support.py",
    "__init__.py"
}

for p in Path("pitchfix").glob("*.py"):
    if p.name in exclude_pitchfix:
        continue

    modules.append(
        Extension(
            f"pitchfix.{p.stem}",
            [str(p)],
            extra_compile_args=[
                "-O3",
                "-march=native",
                "-ffast-math",
                "-funroll-loops"
            ],
        )
    )

for p in Path("pitchfix").glob("*.pyx"):
    if p.name in exclude_pitchfix:
        continue

    modules.append(
        Extension(
            f"pitchfix.{p.stem}",
            [str(p)],
            extra_compile_args=[
                "-O3",
                "-march=native",
                "-ffast-math",
                "-funroll-loops"
            ],
            include_dirs=[numpy.get_include()],
        )
    )

# ========= 编译 samoye（自动跳过 dataclass 文件）=========

targets = [
    "samoye/pitch/core",
    "samoye/crepe",
    "samoye/vad"
]

for folder in targets:
    for p in Path(folder).rglob("*.py"):

        if p.name == "__init__.py":
            continue

        if contains_dataclass(p):
            continue

        module_name = ".".join(p.with_suffix("").parts)

        modules.append(
            Extension(
                module_name,
                [str(p)],
                extra_compile_args=[
                    "-O3",
                    "-march=native",
                    "-ffast-math",
                    "-funroll-loops"
                ],
            )
        )

setup(
    name="pitchfix_fast",
    ext_modules=cythonize(
        modules,
        compiler_directives={
            "language_level": 3,
            "boundscheck": False,
            "wraparound": False,
            "cdivision": True,
        }
    ),
    zip_safe=False,
)