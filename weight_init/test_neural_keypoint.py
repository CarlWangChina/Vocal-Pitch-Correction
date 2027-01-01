import unittest

import numpy as np
import torch

from neural_keypoint import NeuralKeypointAligner
from reference_keypoint import reference_time_shift


class NeuralKeypointAlignerTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.sample_rate = 16000
        t = np.arange(self.sample_rate * 3, dtype=np.float32) / self.sample_rate
        self.ori_wav = (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        self.ref_wav = (0.1 * np.sin(2 * np.pi * 225 * t)).astype(np.float32)
        frame = np.arange(300, dtype=np.float32)
        curve = 220 * np.power(2.0, 0.35 * np.sin(frame / 13))
        curve[:15] = 0
        curve[-15:] = 0
        self.ori_f0 = curve.astype(np.float32)
        self.ref_f0 = np.roll(curve, 3).astype(np.float32)
        self.model = NeuralKeypointAligner(sample_rate=self.sample_rate)

    def test_initial_residual_heads_are_zero(self):
        for head in (self.model.global_shift_head, self.model.segment_shift_head):
            self.assertTrue(torch.equal(head.weight, torch.zeros_like(head.weight)))
            self.assertTrue(torch.equal(head.bias, torch.zeros_like(head.bias)))
        self.assertGreater(
            sum(float(p.abs().sum()) for p in self.model.encoder.parameters()), 0.0
        )

    def test_exact_equivalence_to_reference(self):
        expected = reference_time_shift(
            self.ori_wav,
            self.ref_wav,
            self.ori_f0,
            self.ref_f0,
            self.sample_rate,
        )
        with torch.no_grad():
            actual = self.model(
                self.ori_wav, self.ref_wav, self.ori_f0, self.ref_f0
            )
        self.assertEqual(actual["peaks_ori_sec"], expected["peaks_ori_sec"])
        self.assertTrue(np.array_equal(actual["peaks_ref"], expected["peaks_ref"]))
        self.assertEqual(actual["loud_status"], expected["loud_status"])
        self.assertEqual(actual["global_shift_sec"], expected["global_shift_sec"])
        self.assertEqual(
            actual["global_shift_samples"], expected["global_shift_samples"]
        )
        self.assertEqual(
            actual["raw_segment_shifts"], expected["raw_segment_shifts"]
        )
        self.assertEqual(actual["segment_shifts"], expected["segment_shifts"])
        self.assertTrue(np.array_equal(actual["waveform"], expected["waveform"]))

    def test_nonzero_segment_shift_and_copy(self):
        model = NeuralKeypointAligner(sample_rate=100)
        source = np.arange(100, dtype=np.float32)
        state = {
            "plans": [
                {"begin_sec": 0, "end_sec": 0.2, "raw_shift_samples": 5.0}
            ]
        }
        wav, _, final, segment_shifts, _ = model.apply(
            source, state, global_shift_sec=0, segment_residuals_sec=[0]
        )
        expected = source.copy()
        expected[5:25] = source[:20]
        self.assertEqual(final, [5])
        self.assertEqual(segment_shifts, [(0, 0.2, 0.05)])
        self.assertTrue(np.array_equal(wav, expected))

        wav_residual, _, final_residual, _, _ = model.apply(
            source, state, global_shift_sec=0, segment_residuals_sec=[0.01]
        )
        expected_residual = source.copy()
        expected_residual[6:26] = source[:20]
        self.assertEqual(final_residual, [6])
        self.assertTrue(np.array_equal(wav_residual, expected_residual))

    def test_residual_weight_changes_global_shift(self):
        expected = self.model(
            self.ori_wav,
            self.ref_wav,
            self.ori_f0,
            self.ref_f0,
            use_residual=False,
        )
        with torch.no_grad():
            self.model.global_shift_head.bias.fill_(0.05)
            actual = self.model(
                self.ori_wav, self.ref_wav, self.ori_f0, self.ref_f0
            )
        self.assertAlmostEqual(
            actual["global_shift_sec"], expected["global_shift_sec"] + 0.05, places=7
        )
        self.assertNotEqual(
            actual["global_shift_samples"], expected["global_shift_samples"]
        )


if __name__ == "__main__":
    unittest.main()
