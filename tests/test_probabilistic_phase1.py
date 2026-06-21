from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "highway_anomaly"
sys.path.insert(0, str(BACKEND))

from dataset_probabilistic import split_track_ids  # noqa: E402
from model_probabilistic import (  # noqa: E402
    ProbabilisticTrajectoryAE,
    gaussian_nll_evidence,
)


class ProbabilisticPhase1Tests(unittest.TestCase):
    def test_model_output_shapes_and_variance_initialization(self):
        model = ProbabilisticTrajectoryAE(dropout=0.0)
        model.eval()
        inputs = torch.randn(3, 20, 8)
        mean, logvar = model(inputs)
        self.assertEqual(mean.shape, inputs.shape)
        self.assertEqual(logvar.shape, inputs.shape)
        self.assertTrue(torch.allclose(logvar, torch.zeros_like(logvar)))

    def test_gaussian_nll_matches_direct_formula(self):
        target = torch.tensor([[[2.0]]])
        mean = torch.tensor([[[1.0]]])
        logvar = torch.tensor([[[float(np.log(4.0))]]])
        evidence, clamped = gaussian_nll_evidence(target, mean, logvar)
        expected = 0.5 * (1.0 / 4.0 + np.log(4.0))
        self.assertAlmostEqual(float(evidence.item()), expected, places=6)
        self.assertAlmostEqual(float(clamped.item()), float(logvar.item()), places=6)

    def test_logvar_clamp(self):
        target = torch.zeros(1, 1, 2)
        mean = torch.zeros_like(target)
        logvar = torch.tensor([[[-100.0, 100.0]]])
        _, clamped = gaussian_nll_evidence(target, mean, logvar, -6.0, 4.0)
        self.assertEqual(clamped.tolist(), [[[-6.0, 4.0]]])

    def test_track_split_is_deterministic_and_disjoint(self):
        ids = [f"track_{index:03d}" for index in range(100)]
        train_a, val_a = split_track_ids(ids, val_ratio=0.1, seed=42)
        train_b, val_b = split_track_ids(ids, val_ratio=0.1, seed=42)
        self.assertEqual(train_a, train_b)
        self.assertEqual(val_a, val_b)
        self.assertFalse(set(train_a).intersection(val_a))
        self.assertEqual(len(train_a) + len(val_a), len(ids))
        self.assertEqual(len(val_a), 10)

    def test_legacy_checkpoint_maps_to_mean_head(self):
        checkpoint = BACKEND / "checkpoints" / "transformer_ae.pth"
        if not checkpoint.exists():
            self.skipTest("Legacy checkpoint not available.")
        legacy = torch.load(checkpoint, map_location="cpu")
        model = ProbabilisticTrajectoryAE()
        model.load_legacy_ae(checkpoint)
        self.assertTrue(
            torch.equal(
                model.mean_head[0].weight.detach(),
                legacy["output_layer.0.weight"],
            )
        )
        self.assertTrue(
            torch.equal(
                model.mean_head[2].bias.detach(),
                legacy["output_layer.2.bias"],
            )
        )


if __name__ == "__main__":
    unittest.main()

