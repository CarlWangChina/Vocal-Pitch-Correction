"""Independent original-logic keypoint + DTW pipeline for regression tests."""

import numpy as np

from reference_dtw import dtw_upsample, get_dtw_vec_fast
from reference_keypoint import reference_time_shift


def _apply_f0_map(ref_f0, mapping):
    source = ref_f0.copy()
    result = ref_f0.copy()
    for i in range(len(result)):
        if i < len(mapping) and 0 <= mapping[i] < len(source):
            result[i] = source[mapping[i]]
    return result


def reference_alignment_pipeline(
    ori_wav,
    ref_wav,
    ori_f0,
    ref_f0,
    sample_rate,
    feature_fn,
):
    keypoint_result = reference_time_shift(
        ori_wav, ref_wav, ori_f0, ref_f0, sample_rate
    )
    aligned_features, aligned_f0 = feature_fn(keypoint_result["waveform"])
    ref_features, ref_f0_recomputed = feature_fn(ref_wav)

    min_len = min(len(aligned_features), len(ref_features))
    ori_segment = aligned_features[:min_len]
    ref_segment = ref_features[:min_len]
    f0_map, avg_cost, segment_costs, _ = get_dtw_vec_fast(
        ori_segment,
        ref_segment,
        return_avg_cost=True,
        segments=[(0.0, min_len * 0.02)],
    )
    f0_map_10ms = dtw_upsample(f0_map)
    replaced_f0 = _apply_f0_map(ref_f0_recomputed, f0_map_10ms)

    ori_norm = ori_segment.astype(np.float32, copy=True)
    ref_norm = ref_segment.astype(np.float32, copy=True)
    ori_norm /= np.linalg.norm(ori_norm, axis=1, keepdims=True) + 1e-8
    ref_norm /= np.linalg.norm(ref_norm, axis=1, keepdims=True) + 1e-8
    cost_matrix = 1.0 - np.dot(ori_norm, ref_norm.T)

    return {
        "keypoint": keypoint_result,
        "aligned_ori_features": aligned_features,
        "ref_features": ref_features,
        "aligned_ori_f0": aligned_f0,
        "ref_f0": ref_f0_recomputed,
        "f0_map": f0_map,
        "f0_map_10ms": f0_map_10ms,
        "avg_cost": avg_cost,
        "segment_costs": segment_costs,
        "cost_matrix": cost_matrix,
        "replaced_f0": replaced_f0,
    }
