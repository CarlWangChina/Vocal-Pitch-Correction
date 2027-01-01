"""Run the exact-alignment and differentiable-training smoke experiment."""

import json
from pathlib import Path

import librosa
import numpy as np
import torch

from neural_dtw import NeuralDTWAligner
from reference_dtw import dtw_upsample, get_dtw_vec_fast


ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "initial_dtw_aligner.pt"
RESULTS = ROOT / "experiment_results.json"


def main():
    seed = 20261104
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    config = {
        "feature_dim": 32,
        "max_shift_sec": 3.0,
        "frame_hop_sec": 0.02,
        "normalize_eps": 1e-8,
    }
    initial = NeuralDTWAligner(**config)
    torch.save(
        {"model_state_dict": initial.state_dict(), "config": config}, CHECKPOINT
    )

    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    restored = NeuralDTWAligner(**payload["config"])
    restored.load_state_dict(payload["model_state_dict"])
    restored.eval()

    ori = rng.normal(size=(41, config["feature_dim"])).astype(np.float32)
    ref = rng.normal(size=(38, config["feature_dim"])).astype(np.float32)
    ori[5] = 0.0
    ref[11] = 0.0
    segments = [(0.0, 0.2), (0.2, 0.5), (0.5, 0.8)]

    expected_map, expected_avg, expected_segments, _ = get_dtw_vec_fast(
        ori, ref, return_avg_cost=True, segments=segments
    )
    with torch.no_grad():
        actual = restored(
            torch.from_numpy(ori),
            torch.from_numpy(ref),
            segments=segments,
            return_cost=True,
        )

    ori_norm = ori.copy()
    ref_norm = ref.copy()
    ori_norm /= np.linalg.norm(ori_norm, axis=1, keepdims=True) + 1e-8
    ref_norm /= np.linalg.norm(ref_norm, axis=1, keepdims=True) + 1e-8
    expected_cost = 1.0 - np.dot(ori_norm, ref_norm.T)
    actual_cost = actual["cost_matrix"].numpy()

    hard_checks = {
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
        "upsampled_mapping_equal": restored.upsample_map(actual["f0_map"])
        == dtw_upsample(expected_map),
    }

    trainable = NeuralDTWAligner(feature_dim=8)
    soft_result = trainable(
        torch.randn(9, 8),
        torch.randn(10, 8),
        compute_soft=True,
        tau=0.05,
    )
    soft_value = float(soft_result["soft_dtw"].detach())
    soft_result["soft_dtw"].backward()
    grad = trainable.proj.weight.grad
    grad_norm = float(torch.linalg.vector_norm(grad))
    soft_checks = {
        "finite_loss": bool(np.isfinite(soft_value)),
        "finite_gradient": bool(torch.isfinite(grad).all()),
        "nonzero_gradient": grad_norm > 0.0,
    }

    results = {
        "seed": seed,
        "environment": {
            "python_torch": torch.__version__,
            "numpy": np.__version__,
            "librosa": librosa.__version__,
            "cuda_available": torch.cuda.is_available(),
        },
        "checkpoint": str(CHECKPOINT),
        "hard_dtw": {
            "checks": hard_checks,
            "reference_avg_cost": expected_avg,
            "model_avg_cost": actual["avg_cost"],
            "max_cost_matrix_abs_error": float(
                np.max(np.abs(actual_cost - expected_cost))
            ),
        },
        "soft_dtw": {
            "checks": soft_checks,
            "loss": soft_value,
            "projection_gradient_norm": grad_norm,
        },
    }
    all_passed = all(hard_checks.values()) and all(soft_checks.values())
    results["all_passed"] = all_passed
    RESULTS.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    if not all_passed:
        raise RuntimeError("one or more experiment checks failed")


if __name__ == "__main__":
    main()
