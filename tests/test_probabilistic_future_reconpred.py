from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "highway_anomaly"
sys.path.insert(0, str(BACKEND))

from dataset_probabilistic_recon_pred import _build_windows  # noqa: E402
from eval_probabilistic_recon_pred import aggregate_track_evidence  # noqa: E402
from model_probabilistic_recon_pred import (  # noqa: E402
    DeterministicFutureReconPred,
    GaussianFutureReconPred,
    gaussian_future_evidence,
)
from trajectory_features import COLUMNS  # noqa: E402


SMALL = {
    "input_dim": 8,
    "d_model": 16,
    "nhead": 4,
    "num_layers": 1,
    "dim_feedforward": 32,
    "dropout": 0.0,
    "pred_len": 5,
}


class ProbabilisticFutureReconPredTests(unittest.TestCase):
    def test_model_output_shapes_and_initial_variance(self):
        model = GaussianFutureReconPred(**SMALL).eval()
        source = torch.randn(3, 20, 8)
        reconstruction, mean, logvar = model(source)
        self.assertEqual(reconstruction.shape, source.shape)
        self.assertEqual(mean.shape, (3, 5, 8))
        self.assertEqual(logvar.shape, (3, 5, 8))
        self.assertTrue(torch.allclose(logvar, torch.zeros_like(logvar)))

    def test_common_weights_give_identical_mean_predictions(self):
        deterministic = DeterministicFutureReconPred(**SMALL).eval()
        gaussian = GaussianFutureReconPred(**SMALL).eval()
        gaussian.load_state_dict(deterministic.state_dict(), strict=False)
        source = torch.randn(2, 20, 8)
        det_recon, det_mean = deterministic(source)
        gauss_recon, gauss_mean, _ = gaussian(source)
        self.assertTrue(torch.allclose(det_recon, gauss_recon))
        self.assertTrue(torch.allclose(det_mean, gauss_mean))

    def test_gaussian_evidence_components(self):
        target = torch.tensor([[[2.0]]])
        mean = torch.tensor([[[1.0]]])
        logvar = torch.tensor([[[float(np.log(4.0))]]])
        evidence = gaussian_future_evidence(target, mean, logvar)
        self.assertAlmostEqual(float(evidence["mu_mse"].item()), 1.0, places=6)
        self.assertAlmostEqual(
            float(evidence["standardized"].item()), 0.25, places=6
        )
        expected = 0.5 * (0.25 + np.log(4.0))
        self.assertAlmostEqual(float(evidence["nll"].item()), expected, places=6)

    def test_future_window_construction(self):
        features = np.arange(12 * 8, dtype=np.float32).reshape(12, 8)
        df = pd.DataFrame(
            {
                COLUMNS.track: ["track_1"] * 12,
                COLUMNS.frame: np.arange(12),
            }
        )
        past, future = _build_windows(
            features,
            df,
            {"track_1"},
            seq_len=4,
            pred_len=2,
            stride=2,
        )
        self.assertEqual(past.shape, (4, 4, 8))
        self.assertEqual(future.shape, (4, 2, 8))
        self.assertTrue(np.array_equal(past[0], features[:4]))
        self.assertTrue(np.array_equal(future[0], features[4:6]))

    def test_track_aggregation_places_future_on_future_frames(self):
        reconstruction = np.ones((1, 4), dtype=np.float32)
        future = {"pred_mu_mse": np.full((1, 2), 3.0, dtype=np.float32)}
        curves = aggregate_track_evidence(
            obj_len=6,
            starts=[0],
            seq_len=4,
            pred_len=2,
            reconstruction=reconstruction,
            future_evidence=future,
        )
        self.assertTrue(np.allclose(curves["recon_mse"][:4], 1.0))
        self.assertTrue(np.allclose(curves["pred_mu_mse"][4:], 3.0))


if __name__ == "__main__":
    unittest.main()
