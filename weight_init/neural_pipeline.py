"""Two-stage keypoint + DTW alignment pipeline with exact initialization."""

import numpy as np
from torch import nn

from neural_dtw import NeuralDTWAligner
from neural_keypoint import NeuralKeypointAligner


class NeuralAlignmentPipeline(nn.Module):
    def __init__(
        self,
        feature_dim,
        sample_rate=48000,
        keypoint_hidden_dim=8,
        max_shift_sec=3.0,
        frame_hop_sec=0.02,
    ):
        super().__init__()
        self.keypoint = NeuralKeypointAligner(
            sample_rate=sample_rate, hidden_dim=keypoint_hidden_dim
        )
        self.dtw = NeuralDTWAligner(
            feature_dim=feature_dim,
            max_shift_sec=max_shift_sec,
            frame_hop_sec=frame_hop_sec,
        )

    def get_config(self):
        return {
            "feature_dim": self.dtw.feature_dim,
            "sample_rate": self.keypoint.sample_rate,
            "keypoint_hidden_dim": self.keypoint.hidden_dim,
            "max_shift_sec": float(self.dtw.max_shift_sec),
            "frame_hop_sec": float(self.dtw.frame_hop_sec),
        }

    @staticmethod
    def apply_f0_map(ref_f0, mapping):
        source = ref_f0.copy()
        result = ref_f0.copy()
        for i in range(len(result)):
            if i < len(mapping) and 0 <= mapping[i] < len(source):
                result[i] = source[mapping[i]]
        return result

    def forward(
        self,
        ori_wav,
        ref_wav,
        ori_f0,
        ref_f0,
        feature_fn,
        compute_soft=False,
        tau=0.1,
    ):
        """Run both stages.

        feature_fn receives a waveform at keypoint.sample_rate and returns a
        (50 Hz feature matrix, 100 Hz F0 array) tuple. It is called again on the
        keypoint-shifted waveform, matching the original cache invalidation.
        """
        keypoint_result = self.keypoint(ori_wav, ref_wav, ori_f0, ref_f0)
        aligned_features, aligned_f0 = feature_fn(keypoint_result["waveform"])
        ref_features, ref_f0_recomputed = feature_fn(ref_wav)

        min_len = min(len(aligned_features), len(ref_features))
        ori_segment = aligned_features[:min_len]
        ref_segment = ref_features[:min_len]
        hop = float(self.dtw.frame_hop_sec)
        dtw_result = self.dtw(
            self.dtw.proj.weight.new_tensor(ori_segment),
            self.dtw.proj.weight.new_tensor(ref_segment),
            segments=[(0.0, min_len * hop)],
            compute_soft=compute_soft,
            tau=tau,
            return_cost=True,
        )
        f0_map_10ms = self.dtw.upsample_map(dtw_result["f0_map"])
        replaced_f0 = self.apply_f0_map(ref_f0_recomputed, f0_map_10ms)

        return {
            "keypoint": keypoint_result,
            "aligned_ori_features": aligned_features,
            "ref_features": ref_features,
            "aligned_ori_f0": aligned_f0,
            "ref_f0": ref_f0_recomputed,
            "f0_map": dtw_result["f0_map"],
            "f0_map_10ms": f0_map_10ms,
            "avg_cost": dtw_result["avg_cost"],
            "segment_costs": dtw_result["segment_costs"],
            "cost_matrix": dtw_result["cost_matrix"],
            "soft_dtw": dtw_result.get("soft_dtw"),
            "replaced_f0": replaced_f0,
        }
