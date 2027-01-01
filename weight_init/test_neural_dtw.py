import unittest

import numpy as np
import torch

from neural_dtw import NeuralDTWAligner
from reference_dtw import dtw_upsample, get_dtw_vec_fast


class NeuralDTWAlignerTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.rng = np.random.default_rng(7)
        self.model = NeuralDTWAligner(feature_dim=16)
        self.ori_np = self.rng.normal(size=(37, 16)).astype(np.float32)
        self.ref_np = self.rng.normal(size=(35, 16)).astype(np.float32)
        self.ori_np[4] = 0.0  # exercise the original norm + eps behavior
        self.ref_np[9] = 0.0
        self.segments = [(0.0, 0.2), (0.2, 0.5), (0.5, 0.72)]

    def test_projection_is_identity(self):
        self.assertTrue(torch.equal(self.model.proj.weight, torch.eye(16)))
        self.assertTrue(torch.equal(self.model.proj.bias, torch.zeros(16)))

    def test_cost_matches_original_formula(self):
        ori = self.ori_np.copy()
        ref = self.ref_np.copy()
        ori /= np.linalg.norm(ori, axis=1, keepdims=True) + 1e-8
        ref /= np.linalg.norm(ref, axis=1, keepdims=True) + 1e-8
        expected = 1.0 - np.dot(ori, ref.T)

        with torch.no_grad():
            actual = self.model.cost_matrix(
                torch.from_numpy(self.ori_np), torch.from_numpy(self.ref_np)
            ).numpy()
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)

    def test_hard_dtw_matches_original(self):
        expected_map, expected_avg, expected_segments, _ = get_dtw_vec_fast(
            self.ori_np,
            self.ref_np,
            return_avg_cost=True,
            segments=self.segments,
        )
        with torch.no_grad():
            actual = self.model(
                torch.from_numpy(self.ori_np),
                torch.from_numpy(self.ref_np),
                segments=self.segments,
            )

        self.assertEqual(actual["f0_map"], expected_map)
        self.assertAlmostEqual(actual["avg_cost"], expected_avg, places=6)
        np.testing.assert_allclose(
            actual["segment_costs"], expected_segments, rtol=1e-6, atol=1e-6
        )
        self.assertEqual(
            self.model.upsample_map(actual["f0_map"]), dtw_upsample(expected_map)
        )

    def test_soft_dtw_backpropagates_to_projection(self):
        model = NeuralDTWAligner(feature_dim=8)
        ori = torch.randn(9, 8)
        ref = torch.randn(10, 8)
        result = model(ori, ref, compute_soft=True, tau=0.05)
        self.assertTrue(torch.isfinite(result["soft_dtw"]))
        result["soft_dtw"].backward()

        grad = model.proj.weight.grad
        self.assertIsNotNone(grad)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(torch.linalg.vector_norm(grad).item(), 0.0)
        self.assertIsNotNone(model.proj.bias.grad)


if __name__ == "__main__":
    unittest.main()
