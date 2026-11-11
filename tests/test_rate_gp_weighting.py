import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import rate_models as rm
import run_rates_gp_weighting as gw
from test_rate_dataset import flat_row


def rows():
    return [flat_row(f"{p}{i}", p, rates=(1.0 + i, 10.0 + i), games=1 + i % 12)
            for i, p in enumerate(rm.POSITIONS * 5)]


class WeightTests(unittest.TestCase):
    def test_uniform_weights_are_exactly_one(self):
        self.assertTrue(np.array_equal(gw.row_weights(rows(), "uniform"), np.ones(20)))

    def test_weights_have_unit_mean_per_position_and_follow_gp(self):
        sample = rows() + [flat_row("gp_only", "QB", rates=(None, None), games=3)]
        for weighting in ("sqrt_gp", "gp"):
            weights = gw.row_weights(sample, weighting)
            self.assertEqual(weights[-1], 0.0)
            for position in rm.POSITIONS:
                index = [i for i, r in enumerate(sample[:-1]) if r["position"] == position]
                self.assertTrue(np.isclose(weights[index].mean(), 1.0, rtol=0, atol=1e-12))
                games = np.array([sample[i]["targets"][2] for i in index], dtype=float)
                expected = np.sqrt(games) if weighting == "sqrt_gp" else games
                self.assertTrue(np.allclose(weights[index], expected / expected.mean(), rtol=1e-12, atol=0))

    def test_missing_position_or_partial_pair_fails(self):
        with self.assertRaises(ValueError):
            gw.row_weights([r for r in rows() if r["position"] != "TE"], "gp")
        with self.assertRaises(ValueError):
            gw.row_weights(rows() + [flat_row("partial", "WR", rates=(1.0, None))], "gp")
        with self.assertRaises(ValueError):
            gw.row_weights(rows(), "unknown")


class LossTests(unittest.TestCase):
    def test_unit_weights_reproduce_the_r3_loss_and_gradient_exactly(self):
        generator = torch.Generator().manual_seed(0)
        target = torch.randn(64, 3, generator=generator)
        mask = torch.rand(64, 3, generator=generator) > 0.3
        reference_input = torch.randn(64, 3, generator=generator, requires_grad=True)
        weighted_input = reference_input.detach().clone().requires_grad_(True)
        reference = rm.weighted_huber(reference_input, target, mask, [0.5, 0.5, 0.1])
        weighted = gw.gp_weighted_huber(weighted_input, target, mask, [0.5, 0.5, 0.1], torch.ones(64))
        self.assertTrue(torch.equal(reference, weighted))
        reference.backward()
        weighted.backward()
        self.assertTrue(torch.equal(reference_input.grad, weighted_input.grad))

    def test_weights_scale_rate_terms_only(self):
        prediction, target = torch.ones(2, 3), torch.zeros(2, 3)
        mask = torch.ones(2, 3, dtype=torch.bool)
        loss = gw.gp_weighted_huber(prediction, target, mask, [1.0, 1.0, 1.0], torch.tensor([0.0, 2.0]))
        self.assertAlmostEqual(float(loss), 0.5 + 0.5 + 0.5)  # rate terms mean(w x 0.5) = 0.5; GP term 0.5


class VariantTests(unittest.TestCase):
    def test_parse_variant_round_trips_and_rejects_controls(self):
        self.assertEqual(gw.parse_variant("boosted_tree_h3_destination"), ("boosted_tree", "boosted_tree", 3, True))
        self.assertEqual(gw.parse_variant("gru_pretrained_h3_player"), ("rates_pretrained", "gru", 3, False))
        self.assertEqual(gw.parse_variant("mlp_h1_destination"), ("rates_scratch", "mlp", 1, True))
        for name in ("gru_totals_h3_player", "persistence", "gru_h3_team"):
            with self.assertRaises(ValueError):
                gw.parse_variant(name)


if __name__ == "__main__":
    unittest.main()
