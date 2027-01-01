#!/usr/bin/env python3
"""Generate Chinese TTS speech with MeloTTS and extract 25 Hz features.

Speech audio -> Whisper/HuBERT features via SamoyeExtractor, saved as
<name>.npy (T, FEAT_DIM full build_feature row) for the gate dataset.
"""
from __future__ import annotations

import os
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))
WEIGHT = ROOT / "weight_init"
sys.path.insert(0, str(ROOT / "script/data_preprocess/audio_align"))
sys.path.insert(0, str(WEIGHT))
from samoye_feats import SamoyeExtractor  # noqa: E402
from prepare_toolcall_pair import build_model_feature  # noqa: E402

SENTENCES = [
    "大家好，欢迎来到今天的节目。",
    "现在是北京时间晚上八点，欢迎收听新闻简报。",
    "请你帮我看一下这个文件有没有问题。",
    "我们今天来讨论一下明天的会议安排。",
    "喂，你好，我是快递，你在家吗？",
    "这个问题我需要想一想，稍后回复你。",
    "今天的天气不错，适合出去散步。",
    "记得晚上回来吃饭，我做了一些你喜欢的菜。",
    "各位同事，下午的会议改到三点，请互相转告。",
    "你说的这个方案我觉得可行，就这么办吧。",
    "手机没电了，我先充一会儿电再给你回电话。",
    "这本书我看了三天，终于看完了。",
    "麻烦你把窗户打开，屋里有点闷。",
    "下周我们要去上海出差，你准备一下资料。",
    "小朋友，过马路的时候要看红绿灯。",
    "这份报告的数据还需要再核对一遍。",
    "我最近在学习做饭，虽然做得不太好。",
    "公交车还有五分钟就到站了，我们快走。",
    "你说的那个地方我去过，风景确实不错。",
    "先把重要的事情做完，再处理其他的。",
    "冰箱里没有菜了，下班记得去超市。",
    "这个月的电费又涨了，该节约用电了。",
    "请问去火车站怎么走，我第一次来这个城市。",
    "老板说我最近进步很大，我心里很高兴。",
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, default=2)
    p.add_argument("--out-wav", default=str(WEIGHT / "manual_test/tts_speech"))
    p.add_argument("--out-feat", default=str(WEIGHT / "manual_test/tts_speech_feat"))
    args = p.parse_args()
    wav_dir = Path(args.out_wav)
    feat_dir = Path(args.out_feat)
    wav_dir.mkdir(parents=True, exist_ok=True)
    feat_dir.mkdir(parents=True, exist_ok=True)

    from melo.api import TTS
    tts = TTS(language="ZH", device=f"cuda:{args.gpu}")
    speaker = "ZH"

    extractor = SamoyeExtractor(ROOT / "samoye", device=f"cuda:{args.gpu}",
                                need=("ppg", "vec", "f0"))
    for i, sent in enumerate(SENTENCES):
        name = f"tts_{i:02d}"
        wav44 = wav_dir / f"{name}_44k.wav"
        if not wav44.exists():
            tts.tts_to_file(sent, tts.hps.data.spk2id[speaker],
                            output_path=str(wav44))
        wav16_path = wav_dir / f"{name}.wav"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav44),
                        "-ar", "16000", "-ac", "1", str(wav16_path)],
                       check=True)
        y, sr = sf.read(wav16_path)
        assert sr == 16000
        feat, meta, _, _ = build_model_feature(extractor, y.astype(np.float32))
        np.save(feat_dir / f"{name}.npy", feat)
        print(f"{name}: {meta['model25_frames']} frames  '{sent}'", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
