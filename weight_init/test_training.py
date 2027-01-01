import unittest

import torch

from train_alignment import soft_nearest_distance


class TrainingLossTest(unittest.TestCase):
    def test_soft_nearest_distance_is_finite_and_differentiable(self):
        points = torch.tensor([0.0, 1.0, 2.0])
        references = torch.tensor([0.1, 0.9, 2.2])
        shift = torch.tensor(0.05, requires_grad=True)
        distance = soft_nearest_distance(points + shift, references, 0.02)
        loss = distance.mean()
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(shift.grad)
        self.assertTrue(torch.isfinite(shift.grad))
        self.assertGreater(float(shift.grad.abs()), 0.0)

    def test_soft_nearest_distance_is_not_below_hard_minimum(self):
        points = torch.tensor([0.0, 1.0])
        references = torch.tensor([0.2, 0.8, 1.4])
        soft = soft_nearest_distance(points, references, 0.05)
        hard = (points[:, None] - references[None, :]).abs().min(dim=1).values
        self.assertTrue(torch.all(soft >= hard - 1e-6))


if __name__ == "__main__":
    unittest.main()
