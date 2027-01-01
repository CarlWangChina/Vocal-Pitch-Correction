#!/usr/bin/env python3
import os
import unittest
from pathlib import Path

import numpy as np
import torch

from alignment_prior import (DEFAULT_CKPT, load_alignment_pipeline,
                             shifted_reference_indices)
from pitchfix_dataset import PitchFixDataset

ROOT = Path(str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/weight_init")
DATA = ROOT / "pitchfix_data"


class PitchFixTests(unittest.TestCase):
    def test_shifted_reference_indices(self):
        got = shifted_reference_indices(5, 2, 8)
        np.testing.assert_array_equal(got, [2, 3, 4, 5, 6])
        np.testing.assert_array_equal(
            shifted_reference_indices(4, -1, 5), [0, 0, 1, 2])

    def test_exact_initial_weights(self):
        model, payload = load_alignment_pipeline(DEFAULT_CKPT)
        self.assertTrue(torch.equal(model.dtw.proj.weight,
                                    torch.eye(model.dtw.feature_dim)))
        self.assertTrue(torch.equal(model.dtw.proj.bias,
                                    torch.zeros_like(model.dtw.proj.bias)))
        self.assertAlmostEqual(float(model.dtw.frame_hop_sec), 0.04, places=6)
        self.assertIn("keypoint.encoder.0.weight", payload["model_state_dict"])

    @unittest.skipUnless((DATA / "alignment").is_dir(), "real alignment cache unavailable")
    def test_real_triple_and_map(self):
        sid = (DATA / "ids_smoke.txt").read_text().strip()
        ds = PitchFixDataset([sid], DATA / "cache", DATA / "alignment", 200,
                             is_train=False)
        item = ds[0]
        T = int(item["valid_frames"])
        self.assertGreater(T, 0)
        self.assertEqual(tuple(item["feat_ts"].shape), (200, 1638))
        self.assertEqual(tuple(item["codes_ori"].shape), (200, 16))
        self.assertTrue(torch.isfinite(item["feat_ts"]).all())
        self.assertTrue(torch.isfinite(item["feat_ot"]).all())
        self.assertTrue(bool(item["mask"][T:].all()))
        with np.load(DATA / "alignment" / f"{sid}.npz") as z:
            mapping = z["ts_map"][:T]
        with np.load(DATA / "cache/timeshift" / f"{sid}.npz") as z:
            expected = np.asarray(z["rvq_codes"]).T[mapping]
        np.testing.assert_array_equal(item["codes_ts"][:T].numpy(), expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)
