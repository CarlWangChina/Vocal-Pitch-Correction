#!/usr/bin/env python3
"""Run the production feature extractor on audio_timeshift_ext without editing it."""
import os
from pathlib import Path
import sys

PROD = Path(str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/script/data_preprocess/audio_align")
sys.path.insert(0, str(PROD))
import preprocess_align as pp  # noqa: E402

pp.DATASETS["timeshift"] = (
    "data/audio_timeshift_ext",
    ("ppg", "vec", "f0"),
)

if __name__ == "__main__":
    pp.main()
