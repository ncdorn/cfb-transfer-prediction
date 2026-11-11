import copy
import json
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import rate_models as rm
import run_rates_gru_tuning as gt
from test_rate_dataset import flat_row

SETTINGS = {"hidden_size": 8, "learning_rate": 0.001, "weight_decay": 0.01}
BUDGET = {"max_parameters_per_model": 100000, "batch_size": 4}


def rows():
    return [flat_row(f"{p}{i}", p, rates=(1.0 + i, 10.0 + i), games=4 + i % 8, history_gp=5 if (i // 4) % 2 else None)
            for i, p in enumerate(rm.POSITIONS * 3)]


def fitted(context=True):
    data = rows()
    return data, rm.RatePreprocessor().fit(data, data, 3, context), rm.TargetTransform().fit(data, "rates", 14)


def features(pre, data):
    return {k: torch.from_numpy(v) for k, v in pre.features(data).items()}


def fit(function, settings, seed=0):
    data, pre, transform = fitted()
    return function(settings, pre, transform, data, seed, 4, BUDGET, [0.5, 0.5, 0.1], "gru", data,
                    rm.evaluation_scales(data), 2)


class TrainingTests(unittest.TestCase):
    def assert_same(self, a, b):
        self.assertEqual(list(a[0].state_dict()), list(b[0].state_dict()))
        self.assertTrue(all(torch.equal(a[0].state_dict()[k], b[0].state_dict()[k]) for k in a[0].state_dict()))
        self.assertEqual(a[1]["curve"], b[1]["curve"])
        self.assertEqual(a[1]["best_epoch"], b[1]["best_epoch"])

    def test_without_dropout_reproduces_rate_models_train_bitwise(self):
        for settings in (SETTINGS, {**SETTINGS, "encoder_learning_rate_multiplier": 0.1},
                         {**SETTINGS, "weight_decay": 0.1, "encoder_learning_rate_multiplier": 0.1}):
            self.assert_same(fit(rm.train, settings), fit(gt.train, settings))

    def test_dropout_training_is_seed_deterministic_and_differs_from_base(self):
        dropout = {**SETTINGS, "dropout": 0.1}
        first, second = fit(gt.train, dropout), fit(gt.train, dropout)
        self.assert_same(first, second)
        self.assertNotEqual(first[1]["curve"], fit(gt.train, SETTINGS)[1]["curve"])


class NetworkTests(unittest.TestCase):
    def test_dropout_network_matches_base_keys_and_is_inactive_in_eval(self):
        for context in (False, True):
            data, pre, _ = fitted(context)
            x = features(pre, data)
            base = gt.tuned_network(SETTINGS, x, "gru")
            drop = gt.tuned_network({**SETTINGS, "dropout": 0.1}, x, "gru")
            self.assertNotIsInstance(base, gt.DropoutNetwork)
            self.assertIsInstance(drop, gt.DropoutNetwork)
            self.assertEqual(list(base.state_dict()), list(drop.state_dict()))
            self.assertEqual(sum(p.numel() for p in base.parameters()), sum(p.numel() for p in drop.parameters()))
            drop.load_state_dict(base.state_dict())
            base.eval()
            drop.eval()
            with torch.no_grad():
                self.assertTrue(torch.equal(base(x), drop(x)))
                drop.train()
                torch.manual_seed(0)
                self.assertFalse(torch.equal(base(x), drop(x)))

    def test_unknown_keys_and_bad_dropout_fail(self):
        data, pre, _ = fitted()
        x = features(pre, data)
        for settings in ({**SETTINGS, "momentum": 0.9}, {"hidden_size": 8, "learning_rate": 0.001},
                         {**SETTINGS, "dropout": 1.0}, {**SETTINGS, "dropout": True}):
            with self.assertRaises(ValueError):
                gt.tuned_network(settings, x, "gru")
        with self.assertRaises(ValueError):
            gt.tuned_network({**SETTINGS, "dropout": 0.1}, x, "mlp")


class CandidateTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT / "config/regular_season_rates_gru_tuning.json").read_text())
        self.dev = json.loads((ROOT / "config/regular_season_rates_dev_v2.json").read_text())

    def mutated(self, change):
        config = copy.deepcopy(self.config)
        change(config["grid"]["candidates"])
        return config

    def test_declared_grid_is_valid_and_starts_with_r3(self):
        candidates = gt.validate_candidates(self.config, self.dev)
        self.assertEqual(len(candidates), 12)
        self.assertEqual([c["settings"] for c in candidates[:3]], self.dev["neural"]["gru"])
        self.assertEqual([c["base"] for c in candidates], [0, 1, 2] * 4)

    def test_invalid_grids_fail(self):
        changes = [
            lambda c: c.reverse(),
            lambda c: c[3]["settings"].update(hidden_size=64),
            lambda c: c[4]["settings"].update(learning_rate=0.01),
            lambda c: c[5]["settings"].update(momentum=0.9),
            lambda c: c[6]["settings"].update(encoder_learning_rate_multiplier=0.0),
            lambda c: c.__setitem__(11, copy.deepcopy(c[3])),
            lambda c: c.append({"base": 0, "name": "x", "settings": {**c[0]["settings"], "dropout": 0.2}}),
            lambda c: c[9]["settings"].update(dropout=0.0),
            lambda c: c[3]["settings"].update(encoder_learning_rate_multiplier=1.0),
            lambda c: c[10]["settings"].update(dropout="0.1"),
            lambda c: c[7].update(extra=True),
            lambda c: c[8].update(base=5),
        ]
        for change in changes:
            with self.assertRaises(ValueError):
                gt.validate_candidates(self.mutated(change), self.dev)


if __name__ == "__main__":
    unittest.main()
