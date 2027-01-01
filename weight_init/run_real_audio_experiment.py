"""Compare original DTW and NeuralDTWAligner on real paired vocal clips."""

import argparse
import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

from neural_dtw import NeuralDTWAligner
from reference_dtw import dtw_upsample, get_dtw_vec_fast


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
DATA = PROJECT / "data/audio_ori_ext/m4singer"
ORI_DIR = DATA / "Alto-5#有一种悲伤"
REF_DIR = DATA / "Alto-3#有一种悲伤"
CLIPS = ("0000.wav", "0001.wav", "0002.wav")


def load_wav16(path: Path) -> np.ndarray:
    wav, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1, dtype=np.float32)
    if sample_rate != 16000:
        wav = librosa.resample(wav, orig_sr=sample_rate, target_sr=16000)
    return np.ascontiguousarray(wav, dtype=np.float32)


def apply_f0_map(ref_f0: np.ndarray, mapping: list[int]) -> np.ndarray:
    """Reproduce Pipeline.full_vec_match(apply_to_ref=True) on F0 values."""
    source = ref_f0.copy()
    result = ref_f0.copy()
    for i in range(len(result)):
        if i < len(mapping) and 0 <= mapping[i] < len(source):
            result[i] = source[mapping[i]]
    return result


def compare_one(
    model: NeuralDTWAligner,
    ori: np.ndarray,
    ref: np.ndarray,
    ref_f0: np.ndarray,
) -> dict:
    # Match Pipeline.full_vec_match: truncate both feature sequences together.
    min_len = min(len(ori), len(ref))
    ori = ori[:min_len]
    ref = ref[:min_len]
    segments = [(0.0, min_len * 0.02)]

    expected_map, expected_avg, expected_segments, _ = get_dtw_vec_fast(
        ori, ref, return_avg_cost=True, segments=segments
    )
    with torch.no_grad():
        actual = model(
            torch.from_numpy(ori),
            torch.from_numpy(ref),
            segments=segments,
            return_cost=True,
        )

    ori_norm = ori.astype(np.float32, copy=True)
    ref_norm = ref.astype(np.float32, copy=True)
    ori_norm /= np.linalg.norm(ori_norm, axis=1, keepdims=True) + 1e-8
    ref_norm /= np.linalg.norm(ref_norm, axis=1, keepdims=True) + 1e-8
    expected_cost = 1.0 - np.dot(ori_norm, ref_norm.T)
    actual_cost = actual["cost_matrix"].numpy()

    expected_up = dtw_upsample(expected_map)
    actual_up = model.upsample_map(actual["f0_map"])
    expected_f0 = apply_f0_map(ref_f0, expected_up)
    actual_f0 = apply_f0_map(ref_f0, actual_up)

    checks = {
        "mapping_equal": actual["f0_map"] == expected_map,
        "avg_cost_equal": bool(
            np.isclose(actual["avg_cost"], expected_avg, rtol=1e-6, atol=1e-6)
        ),
        "segment_costs_equal": bool(
            np.allclose(
                actual["segment_costs"], expected_segments, rtol=1e-6, atol=1e-6
            )
        ),
        "cost_matrix_equal": bool(
            np.allclose(actual_cost, expected_cost, rtol=1e-6, atol=1e-6)
        ),
        "upsampled_mapping_equal": actual_up == expected_up,
        "replaced_f0_equal": bool(np.array_equal(actual_f0, expected_f0)),
    }
    return {
        "feature_frames": min_len,
        "ref_f0_frames": len(ref_f0),
        "checks": checks,
        "reference_avg_cost": expected_avg,
        "model_avg_cost": actual["avg_cost"],
        "max_cost_matrix_abs_error": float(np.max(np.abs(actual_cost - expected_cost))),
        "changed_f0_frames": int(np.count_nonzero(actual_f0 != ref_f0)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--output", default="real_audio_results.json")
    args = parser.parse_args()

    import sys

    sys.path.insert(
        0, str(PROJECT / "script/data_preprocess/audio_align")
    )
    from samoye_feats import SamoyeExtractor

    extractor = SamoyeExtractor(
        PROJECT / "samoye", device=args.device, need=("ppg", "vec", "f0")
    )
    models = {
        "whisper": NeuralDTWAligner(feature_dim=extractor.ppg_dim).eval(),
        "hubert": NeuralDTWAligner(feature_dim=256).eval(),
    }
    checkpoints = {}
    for name, model in models.items():
        path = ROOT / f"initial_{name}_dtw_aligner.pt"
        torch.save(
            {"model_state_dict": model.state_dict(), "config": model.get_config()},
            path,
        )
        checkpoints[name] = str(path)

    cases = []
    for index, clip in enumerate(CLIPS):
        ori_path = ORI_DIR / clip
        ref_path = REF_DIR / clip
        ori_wav = load_wav16(ori_path)
        ref_wav = load_wav16(ref_path)

        # Whisper feature extraction intentionally includes the same noise as the
        # existing extractor. A fixed seed makes this experiment reproducible.
        torch.manual_seed(20261105 + index)
        ori_ppg = extractor.ppg(ori_wav)
        ref_ppg = extractor.ppg(ref_wav)
        ori_vec = extractor.vec(ori_wav)
        ref_vec = extractor.vec(ref_wav)
        _, _ = extractor.f0(ori_wav)
        ref_f0, _ = extractor.f0(ref_wav)

        record = {
            "clip": clip,
            "ori_audio": str(ori_path),
            "ref_audio": str(ref_path),
            "ori_duration_sec": len(ori_wav) / 16000,
            "ref_duration_sec": len(ref_wav) / 16000,
            "whisper": compare_one(
                models["whisper"], ori_ppg, ref_ppg, ref_f0
            ),
            "hubert": compare_one(
                models["hubert"], ori_vec, ref_vec, ref_f0
            ),
        }
        cases.append(record)
        print(
            f"{clip}: "
            + ", ".join(
                f"{name} avg={record[name]['model_avg_cost']:.6f} "
                f"equal={all(record[name]['checks'].values())}"
                for name in ("whisper", "hubert")
            ),
            flush=True,
        )

    all_passed = all(
        all(record[name]["checks"].values())
        for record in cases
        for name in ("whisper", "hubert")
    )
    results = {
        "data": {
            "ori_dir": str(ORI_DIR),
            "ref_dir": str(REF_DIR),
            "clips": list(CLIPS),
        },
        "device": args.device,
        "checkpoints": checkpoints,
        "cases": cases,
        "comparisons": len(cases) * 2,
        "all_passed": all_passed,
    }
    output = ROOT / args.output
    output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output), "all_passed": all_passed}, indent=2))
    if not all_passed:
        raise RuntimeError("one or more real-audio equivalence checks failed")


if __name__ == "__main__":
    main()
