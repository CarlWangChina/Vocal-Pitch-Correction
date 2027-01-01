"""Real-audio regression test for the combined keypoint + DTW model."""

import argparse
import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

from neural_pipeline import NeuralAlignmentPipeline
from reference_pipeline import reference_alignment_pipeline


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
DATA = PROJECT / "data/audio_ori_ext/m4singer"
ORI_DIR = DATA / "Alto-5#有一种悲伤"
REF_DIR = DATA / "Alto-3#有一种悲伤"
CLIPS = ("0000.wav", "0001.wav", "0002.wav")
RESULTS = ROOT / "real_pipeline_results.json"


def load_audio(path, sample_rate):
    wav, source_rate = sf.read(path, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1, dtype=np.float32)
    if source_rate != sample_rate:
        wav = librosa.resample(wav, orig_sr=source_rate, target_sr=sample_rate)
    return np.ascontiguousarray(wav, dtype=np.float32)


def load_pipeline(feature_name, feature_dim, sample_rate):
    pipeline = NeuralAlignmentPipeline(
        feature_dim=feature_dim, sample_rate=sample_rate
    )
    keypoint = torch.load(
        ROOT / "initial_keypoint_aligner.pt", map_location="cpu", weights_only=True
    )
    dtw = torch.load(
        ROOT / f"initial_{feature_name}_dtw_aligner.pt",
        map_location="cpu",
        weights_only=True,
    )
    pipeline.keypoint.load_state_dict(keypoint["model_state_dict"])
    pipeline.dtw.load_state_dict(dtw["model_state_dict"])
    pipeline.eval()
    checkpoint = ROOT / f"initial_alignment_pipeline_{feature_name}.pt"
    torch.save(
        {"model_state_dict": pipeline.state_dict(), "config": pipeline.get_config()},
        checkpoint,
    )
    return pipeline, checkpoint


def compare(expected, actual):
    expected_cost = expected["cost_matrix"]
    actual_cost = actual["cost_matrix"].numpy()
    checks = {
        "keypoint_waveform_equal": bool(
            np.array_equal(
                actual["keypoint"]["waveform"], expected["keypoint"]["waveform"]
            )
        ),
        "keypoint_global_shift_equal": actual["keypoint"]["global_shift_sec"]
        == expected["keypoint"]["global_shift_sec"],
        "keypoint_segment_shifts_equal": actual["keypoint"]["segment_shifts"]
        == expected["keypoint"]["segment_shifts"],
        "aligned_features_equal": bool(
            np.array_equal(
                actual["aligned_ori_features"], expected["aligned_ori_features"]
            )
        ),
        "reference_features_equal": bool(
            np.array_equal(actual["ref_features"], expected["ref_features"])
        ),
        "aligned_f0_equal": bool(
            np.array_equal(actual["aligned_ori_f0"], expected["aligned_ori_f0"])
        ),
        "reference_f0_equal": bool(
            np.array_equal(actual["ref_f0"], expected["ref_f0"])
        ),
        "dtw_mapping_equal": actual["f0_map"] == expected["f0_map"],
        "upsampled_mapping_equal": actual["f0_map_10ms"]
        == expected["f0_map_10ms"],
        "avg_cost_equal": bool(
            np.isclose(actual["avg_cost"], expected["avg_cost"], rtol=1e-6, atol=1e-6)
        ),
        "segment_costs_equal": bool(
            np.allclose(
                actual["segment_costs"], expected["segment_costs"], rtol=1e-6, atol=1e-6
            )
        ),
        "cost_matrix_equal": bool(
            np.allclose(actual_cost, expected_cost, rtol=1e-6, atol=1e-6)
        ),
        "replaced_f0_equal": bool(
            np.array_equal(actual["replaced_f0"], expected["replaced_f0"])
        ),
    }
    diagnostics = {
        "max_aligned_feature_abs_error": float(
            np.max(np.abs(actual["aligned_ori_features"] - expected["aligned_ori_features"]))
        ),
        "max_cost_matrix_abs_error": float(np.max(np.abs(actual_cost - expected_cost))),
    }
    return checks, diagnostics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--sample-rate", type=int, default=48000)
    args = parser.parse_args()

    import sys

    sys.path.insert(0, str(PROJECT / "script/data_preprocess/audio_align"))
    from samoye_feats import SamoyeExtractor

    extractor = SamoyeExtractor(
        PROJECT / "samoye", device=args.device, need=("ppg", "vec", "f0")
    )
    pipelines, checkpoints = {}, {}
    for name, dim in (("whisper", extractor.ppg_dim), ("hubert", 256)):
        pipelines[name], checkpoints[name] = load_pipeline(
            name, dim, args.sample_rate
        )

    cases = []
    for index, clip in enumerate(CLIPS):
        ori_path = ORI_DIR / clip
        ref_path = REF_DIR / clip
        ori_wav = load_audio(ori_path, args.sample_rate)
        ref_wav = load_audio(ref_path, args.sample_rate)
        ori_f0, _ = extractor.f0(load_audio(ori_path, 16000))
        ref_f0, _ = extractor.f0(load_audio(ref_path, 16000))
        record = {"clip": clip}

        for feature_index, name in enumerate(("whisper", "hubert")):
            f0_cache = {}

            def feature_fn(wav):
                wav16 = librosa.resample(
                    wav, orig_sr=args.sample_rate, target_sr=16000
                )
                wav16 = np.ascontiguousarray(wav16, dtype=np.float32)
                features = (
                    extractor.ppg(wav16)
                    if name == "whisper"
                    else extractor.vec(wav16)
                )
                cache_key = wav16.tobytes()
                if cache_key not in f0_cache:
                    f0_cache[cache_key], _ = extractor.f0(wav16)
                return features, f0_cache[cache_key]

            seed = 20261105 + index * 10 + feature_index
            torch.manual_seed(seed)
            expected = reference_alignment_pipeline(
                ori_wav, ref_wav, ori_f0, ref_f0, args.sample_rate, feature_fn
            )
            torch.manual_seed(seed)
            with torch.no_grad():
                actual = pipelines[name](
                    ori_wav, ref_wav, ori_f0, ref_f0, feature_fn
                )
            checks, diagnostics = compare(expected, actual)
            record[name] = {
                "checks": checks,
                **diagnostics,
                "global_shift_sec": actual["keypoint"]["global_shift_sec"],
                "feature_frames": len(actual["f0_map"]),
                "avg_cost": actual["avg_cost"],
                "changed_f0_frames": int(
                    np.count_nonzero(actual["replaced_f0"] != actual["ref_f0"])
                ),
            }
            failed = [key for key, passed in checks.items() if not passed]
            print(
                f"{clip} {name}: global={actual['keypoint']['global_shift_sec']:.6f} "
                f"avg={actual['avg_cost']:.6f} equal={all(checks.values())} "
                f"failed={failed} diagnostics={diagnostics}",
                flush=True,
            )
        cases.append(record)

    all_passed = all(
        all(record[name]["checks"].values())
        for record in cases
        for name in ("whisper", "hubert")
    )
    results = {
        "clips": list(CLIPS),
        "sample_rate": args.sample_rate,
        "device": args.device,
        "checkpoints": {k: str(v) for k, v in checkpoints.items()},
        "cases": cases,
        "comparisons": len(cases) * 2,
        "all_passed": all_passed,
    }
    RESULTS.write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"output": str(RESULTS), "all_passed": all_passed}, indent=2))
    if not all_passed:
        raise RuntimeError("one or more combined pipeline checks failed")


if __name__ == "__main__":
    main()
