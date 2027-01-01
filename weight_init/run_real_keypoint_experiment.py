"""Validate keypoint alignment and waveform edits on real paired vocals."""

import argparse
import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

from neural_keypoint import NeuralKeypointAligner
from reference_keypoint import reference_time_shift


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
DATA = PROJECT / "data/audio_ori_ext/m4singer"
ORI_DIR = DATA / "Alto-5#有一种悲伤"
REF_DIR = DATA / "Alto-3#有一种悲伤"
CLIPS = ("0000.wav", "0001.wav", "0002.wav")
CHECKPOINT = ROOT / "initial_keypoint_aligner.pt"
RESULTS = ROOT / "real_keypoint_results.json"


def load_audio(path, sample_rate):
    wav, source_rate = sf.read(path, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1, dtype=np.float32)
    if source_rate != sample_rate:
        wav = librosa.resample(wav, orig_sr=source_rate, target_sr=sample_rate)
    return np.ascontiguousarray(wav, dtype=np.float32)


def compare(expected, actual):
    wave_error = (
        float(np.max(np.abs(actual["waveform"] - expected["waveform"])))
        if actual["waveform"].shape == expected["waveform"].shape
        else None
    )
    checks = {
        "lufs_available_equal": actual["lufs_available"]
        == expected["lufs_available"],
        "filled_lufs_equal": actual["lufs_available_filled"]
        == expected["lufs_available_filled"],
        "ori_peak_seconds_equal": actual["peaks_ori_sec"]
        == expected["peaks_ori_sec"],
        "ref_peaks_equal": bool(
            np.array_equal(actual["peaks_ref"], expected["peaks_ref"])
        ),
        "loud_segments_equal": actual["loud_status"] == expected["loud_status"],
        "global_shift_equal": actual["global_shift_sec"]
        == expected["global_shift_sec"],
        "global_shift_samples_equal": actual["global_shift_samples"]
        == expected["global_shift_samples"],
        "raw_segment_shifts_equal": actual["raw_segment_shifts"]
        == expected["raw_segment_shifts"],
        "segment_shifts_equal": actual["segment_shifts"]
        == expected["segment_shifts"],
        "waveform_shape_equal": actual["waveform"].shape
        == expected["waveform"].shape,
        "waveform_equal": bool(
            np.array_equal(actual["waveform"], expected["waveform"])
        ),
        "all_residuals_zero": actual["global_residual_sec"] == 0.0
        and all(x == 0.0 for x in actual["segment_residuals_sec"]),
    }
    return checks, wave_error


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--sample-rate", type=int, default=48000)
    parser.add_argument("--clips", nargs="+", default=list(CLIPS))
    parser.add_argument("--output", default=RESULTS.name)
    args = parser.parse_args()
    clips = tuple(args.clips)
    output = ROOT / args.output

    import sys

    sys.path.insert(0, str(PROJECT / "script/data_preprocess/audio_align"))
    from samoye_feats import SamoyeExtractor

    torch.manual_seed(20261105)
    initial = NeuralKeypointAligner(sample_rate=args.sample_rate)
    torch.save(
        {"model_state_dict": initial.state_dict(), "config": initial.get_config()},
        CHECKPOINT,
    )
    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model = NeuralKeypointAligner(**payload["config"])
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    extractor = SamoyeExtractor(
        PROJECT / "samoye", device=args.device, need=("f0",)
    )
    cases = []
    for clip in clips:
        ori_path = ORI_DIR / clip
        ref_path = REF_DIR / clip
        ori_wav = load_audio(ori_path, args.sample_rate)
        ref_wav = load_audio(ref_path, args.sample_rate)
        ori_f0, _ = extractor.f0(load_audio(ori_path, 16000))
        ref_f0, _ = extractor.f0(load_audio(ref_path, 16000))

        expected = reference_time_shift(
            ori_wav, ref_wav, ori_f0, ref_f0, args.sample_rate
        )
        with torch.no_grad():
            actual = model(ori_wav, ref_wav, ori_f0, ref_f0)
        checks, wave_error = compare(expected, actual)
        record = {
            "clip": clip,
            "ori_audio": str(ori_path),
            "ref_audio": str(ref_path),
            "ori_duration_sec": len(ori_wav) / args.sample_rate,
            "ref_duration_sec": len(ref_wav) / args.sample_rate,
            "ori_peak_count": len(expected["peaks_ori_sec"]),
            "ref_peak_count": len(expected["peaks_ref_sec"]),
            "global_shift_sec": actual["global_shift_sec"],
            "global_shift_samples": actual["global_shift_samples"],
            "raw_segment_shifts": actual["raw_segment_shifts"],
            "final_segment_shifts": actual["final_segment_shifts"],
            "segment_shifts": actual["segment_shifts"],
            "waveform_samples": len(actual["waveform"]),
            "max_abs_waveform_error": wave_error,
            "checks": checks,
        }
        cases.append(record)
        print(
            f"{clip}: peaks={record['ori_peak_count']}/{record['ref_peak_count']} "
            f"global={actual['global_shift_sec']:.9f}s "
            f"samples={actual['global_shift_samples']} "
            f"segments={actual['final_segment_shifts']} "
            f"equal={all(checks.values())}",
            flush=True,
        )

    all_passed = all(all(case["checks"].values()) for case in cases)
    results = {
        "data": {
            "ori_dir": str(ORI_DIR),
            "ref_dir": str(REF_DIR),
            "clips": list(clips),
        },
        "device": args.device,
        "sample_rate": args.sample_rate,
        "checkpoint": str(CHECKPOINT),
        "cases": cases,
        "nonzero_global_cases": sum(c["global_shift_samples"] != 0 for c in cases),
        "nonzero_segment_cases": sum(
            any(shift != 0 for shift in c["final_segment_shifts"]) for c in cases
        ),
        "all_passed": all_passed,
    }
    output.write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"output": str(output), "all_passed": all_passed}, indent=2))
    if not all_passed:
        raise RuntimeError("one or more keypoint equivalence checks failed")


if __name__ == "__main__":
    main()
