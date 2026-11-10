import copy
import json
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from diagnose_mlp_random_split import (athlete_overlap, fit_preprocessing, run,
                                       split_pairs, transfer_pool)
from phase2_models import Network, digest, load_dataset, metrics, predict_network
import test_phase2


class RandomSplitTests(unittest.TestCase):
    def test_pool_deduplicates_folds_and_excludes_other_cohorts_and_test(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = test_phase2.Phase2Tests()
            fixture.setUp()
            fixture.fixture(root)
            manifest, rows = load_dataset(root)
            pool = transfer_pool(rows, manifest, [2023, 2024])
            self.assertEqual(len(pool), 192)
            self.assertEqual(len({r["example_id"] for r in pool}), len(pool))
            self.assertEqual({r["cohort"] for r in pool}, {"transfer"})
            self.assertTrue(all(r["outcome_year"] < 2025 for r in pool))
            training, dev = split_pairs(pool, 0.1, 0)
            training_again, dev_again = split_pairs(pool, 0.1, 0)
            self.assertEqual(training, training_again)
            self.assertEqual(dev, dev_again)
            self.assertEqual(len(dev), 20)
            self.assertFalse({r["example_id"] for r in training} & {r["example_id"] for r in dev})
            self.assertEqual({r["example_id"] for r in training + dev}, {r["example_id"] for r in pool})
            self.assertEqual({r["position"] for r in dev}, {"QB", "RB", "WR", "TE"})
            training_80, dev_20 = split_pairs(pool, 0.2, 0)
            self.assertEqual(len(training_80), 153)
            self.assertEqual(len(dev_20), 39)
            self.assertFalse({r["example_id"] for r in training_80} & {r["example_id"] for r in dev_20})
            inner, validation = split_pairs(training, 0.1, 10000)
            self.assertFalse({r["example_id"] for r in inner + validation} & {r["example_id"] for r in dev})
            self.assertGreater(athlete_overlap(training, dev)["shared_athletes"], 0)
            with self.assertRaisesRegex(ValueError, "fraction"):
                split_pairs(pool, 1, 0)

    def test_end_to_end_preserves_references_and_reloads_checkpoints(self):
        for config_name, training_rows, development_rows in (
                ("mlp_random_split_diagnostic.json", 172, 20),
                ("mlp_random_split_80_20_diagnostic.json", 153, 39)):
            with self.subTest(config=config_name):
                self.check_run(config_name, training_rows, development_rows)

    def check_run(self, config_name, training_rows, development_rows):
        fixture = test_phase2.Phase2Tests()
        fixture.setUp()
        with tempfile.TemporaryDirectory() as directory, threadpool_limits(limits=1):
            root = Path(directory)
            manifest = fixture.fixture(root)
            config = json.loads((Path(__file__).resolve().parents[1] / "config" / config_name).read_text())
            config.update(epochs=2, pilot_epochs=1, split_seeds=[0], seeds=[0, 1, 2], early_stopping_patience=1)
            config_path = root / "random.json"
            config_path.write_text(json.dumps(config))
            scales = fixture.scales
            measured = metrics(fixture.validation, np.array([r["targets"] for r in fixture.validation]), scales)
            prior = {"flat_sha256": manifest["outputs"]["flat.jsonl"]["sha256"],
                     "cumulative_development_hours": 0.1, "config": {"treatments": config["treatments"]},
                     "budget_revision": {"revised_cap": 18},
                     "fits": [{"treatment": t["name"], "metrics": {"training": measured, "development": measured}}
                              for t in config["treatments"]],
                     "summary": {t["name"]: {"equal_year_average": {"training": 0, "development": 0}}
                                 for t in config["treatments"]}}
            prior_path = root / "prior.json"
            prior_path.write_text(json.dumps(prior))
            before = digest(prior_path)
            accounting_path = root / "accounting.json"
            accounting_path.write_text(json.dumps({"flat_sha256": prior["flat_sha256"],
                "cumulative_development_hours": 0.2, "budget_revision": prior["budget_revision"]}))
            args = Namespace(config=config_path, dataset_dir=root, prior_run=accounting_path,
                             reference_run=prior_path, output_dir=root / "random")
            report = run(args)
            self.assertFalse(report["test_2025_evaluated"])
            self.assertEqual(len(report["fits"]), 7)
            self.assertEqual(digest(prior_path), before)
            self.assertGreater(report["cumulative_development_hours"], 0.2)
            self.assertEqual(report["prior_run_sha256"], digest(accounting_path))
            self.assertEqual(report["temporal_reference_run_sha256"], before)
            _, rows = load_dataset(root)
            parts = report["partitions"]["0"]
            self.assertEqual(parts["training"]["rows"], training_rows)
            self.assertEqual(parts["development"]["rows"], development_rows)
            player_rows = [rows[key] for key in manifest["folds"]["2024"]["partitions"]["pretraining"]]
            training = [rows[key] for key in parts["training"]["example_ids"]]
            development = [rows[key] for key in parts["development"]["example_ids"]]
            preprocessing = fit_preprocessing(player_rows, training)
            # Held-out targets and destination features never enter fitted moments.
            changed = copy.deepcopy(development)
            for row in changed:
                row["targets"] = [1e10, 1e10]
                row["destination"] = [1e10] * 6
            preprocessing.features(changed)
            self.assertEqual(preprocessing.metadata(), fit_preprocessing(player_rows, training).metadata())
            records = [json.loads(line) for line in (args.output_dir / "predictions.jsonl").read_text().splitlines()]
            for fit in report["fits"]:
                if fit["treatment"] == "persistence":
                    continue
                self.assertEqual(fit["epochs"], fit["inner_training"]["best_epoch"])
                self.assertEqual(fit["preprocessing"], preprocessing.metadata())
                inner = [rows[key] for key in parts["inner_training"]["example_ids"]]
                self.assertEqual(fit["inner_preprocessing"], fit_preprocessing(player_rows, inner).metadata())
                self.assertEqual(digest(fit["checkpoint"]), fit["checkpoint_sha256"])
                saved = torch.load(fit["checkpoint"], weights_only=True)
                features = preprocessing.features(training)
                model = Network(features["player"].shape[1], features["destination"].shape[1], 32)
                model.load_state_dict(saved["state_dict"])
                predictions = predict_network(model, preprocessing, development)
                stored = [r["prediction"] for r in records if r["seed"] == fit["seed"] and r["treatment"] == fit["treatment"]]
                np.testing.assert_allclose(predictions, stored)
            with self.assertRaises(FileExistsError):
                run(args)


if __name__ == "__main__":
    unittest.main()
