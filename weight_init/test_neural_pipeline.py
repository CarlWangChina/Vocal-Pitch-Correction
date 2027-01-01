import unittest

import numpy as np
import torch

from neural_pipeline import NeuralAlignmentPipeline
from reference_pipeline import reference_alignment_pipeline


class NeuralAlignmentPipelineTest(unittest.TestCase):
    def test_two_stage_pipeline_matches_reference(self):
        sample_rate = 16000
        t = np.arange(sample_rate * 3, dtype=np.float32) / sample_rate
        ori_wav = (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        ref_wav = (0.1 * np.sin(2 * np.pi * 225 * t)).astype(np.float32)
        frame = np.arange(300, dtype=np.float32)
        curve = 220 * np.power(2.0, 0.35 * np.sin(frame / 13))
        curve[:15] = 0
        curve[-15:] = 0
        ori_f0 = curve.astype(np.float32)
        ref_f0 = np.roll(curve, 3).astype(np.float32)

        def feature_fn(wav):
            count = len(wav) // 320
            trimmed = wav[: count * 320].reshape(count, 320)
            time_index = np.arange(count, dtype=np.float32)
            features = np.stack(
                (
                    trimmed.mean(axis=1),
                    trimmed.std(axis=1),
                    trimmed.max(axis=1),
                    trimmed.min(axis=1),
                    time_index * 1e-3,
                    0.05 * np.sin(time_index * 0.17),
                ),
                axis=1,
            ).astype(np.float32)
            return features, np.ones(count * 2, dtype=np.float32) * 220

        torch.manual_seed(19)
        model = NeuralAlignmentPipeline(feature_dim=6, sample_rate=sample_rate)
        expected = reference_alignment_pipeline(
            ori_wav, ref_wav, ori_f0, ref_f0, sample_rate, feature_fn
        )
        with torch.no_grad():
            actual = model(ori_wav, ref_wav, ori_f0, ref_f0, feature_fn)

        self.assertTrue(
            np.array_equal(
                actual["keypoint"]["waveform"], expected["keypoint"]["waveform"]
            )
        )
        self.assertTrue(
            np.array_equal(actual["aligned_ori_features"], expected["aligned_ori_features"])
        )
        self.assertEqual(actual["f0_map"], expected["f0_map"])
        self.assertEqual(actual["f0_map_10ms"], expected["f0_map_10ms"])
        self.assertAlmostEqual(actual["avg_cost"], expected["avg_cost"], places=6)
        self.assertTrue(np.array_equal(actual["replaced_f0"], expected["replaced_f0"]))
        self.assertTrue(any(k.startswith("keypoint.") for k in model.state_dict()))
        self.assertTrue(any(k.startswith("dtw.") for k in model.state_dict()))


if __name__ == "__main__":
    unittest.main()
