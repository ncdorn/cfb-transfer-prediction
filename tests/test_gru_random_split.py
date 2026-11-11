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

from diagnose_gru_random_split import fit_preprocessing, run, split_athletes
from diagnose_mlp_random_split import transfer_pool
from phase2_models import Network, digest, load_dataset, metrics, predict_network
import test_phase2


class GruRandomSplitTests(unittest.TestCase):
    def test_split_groups_athletes_and_is_deterministic(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = test_phase2.Phase2Tests()
            fixture.setUp()
            fixture.fixture(root)
            manifest, rows = load_dataset(root)
            pool = transfer_pool(rows, manifest, [2023, 2024])
            training, dev = split_athletes(pool, 0.2, 0)
            self.assertEqual(split_athletes(pool, 0.2, 0), (training, dev))
            self.assertNotEqual(split_athletes(pool, 0.2, 1)[1], dev)
            self.assertFalse({r["player_id"] for r in training} & {r["player_id"] for r in dev})
            self.assertEqual({r["example_id"] for r in training + dev}, {r["example_id"] for r in pool})
            self.assertEqual({r["position"] for r in dev}, {"QB", "RB", "WR", "TE"})
            self.assertAlmostEqual(len(dev) / len(pool), 0.2, delta=0.05)
            inner, validation = split_athletes(training, 0.1, 10000)
            self.assertFalse({r["player_id"] for r in inner} & {r["player_id"] for r in validation})
            self.assertFalse({r["example_id"] for r in inner + validation} & {r["example_id"] for r in dev})
            for fraction in (0, 0.3, 1):
                with self.assertRaisesRegex(ValueError, "fraction"):
                    split_athletes(pool, fraction, 0)

    def test_end_to_end_reloads_checkpoints(self):
        fixture = test_phase2.Phase2Tests()
        fixture.setUp()
        with tempfile.TemporaryDirectory() as directory, threadpool_limits(limits=1):
            root = Path(directory)
            manifest = fixture.fixture(root)
            config = json.loads((Path(__file__).resolve().parents[1] / "config" /
                                 "gru_random_split_80_20_diagnostic.json").read_text())
            config.update(epochs=2, pilot_epochs=1, split_seeds=[0], early_stopping_patience=1,
                          internal_validation_fraction=0.25)
            config_path = root / "random.json"
            config_path.write_text(json.dumps(config))
            measured = metrics(fixture.validation, np.array([r["targets"] for r in fixture.validation]), fixture.scales)
            reference = {"flat_sha256": manifest["outputs"]["flat.jsonl"]["sha256"], "test_2025_evaluated": False,
                         "cumulative_development_hours": 0.1, "selected": {}, "fits": []}
            for t in config["treatments"]:
                settings = {k: v for k, v in t.items() if k not in ("name", "destination_context")}
                reference["selected"][t["name"]] = {"configuration_index": 0, "settings": settings, "selection_score": 0.5}
                reference["fits"].append({"variant": t["name"], "configuration_index": 0,
                                          "metrics": measured, "training_metrics": measured})
            reference_path = root / "reference.json"
            reference_path.write_text(json.dumps(reference))
            before = digest(reference_path)
            accounting_path = root / "accounting.json"
            accounting_path.write_text(json.dumps({"cumulative_development_hours": 0.2}))
            args = Namespace(config=config_path, dataset_dir=root, prior_run=accounting_path,
                             reference_run=reference_path, output_dir=root / "random")
            report = run(args)
            self.assertFalse(report["test_2025_evaluated"])
            self.assertEqual(len(report["fits"]), 7)
            self.assertEqual(digest(reference_path), before)
            self.assertGreater(report["cumulative_development_hours"], 0.2)
            self.assertEqual(report["temporal_reference"]["gru_h3_player"]["common_scales"]["development"], 0)
            parts = report["partitions"]["0"]
            self.assertEqual(parts["athlete_overlap"]["shared_athletes"], 0)
            self.assertEqual(parts["inner_athlete_overlap"]["shared_athletes"], 0)
            _, rows = load_dataset(root)
            player_rows = [rows[key] for key in manifest["folds"]["2024"]["partitions"]["pretraining"]]
            training = [rows[key] for key in parts["training"]["example_ids"]]
            inner = [rows[key] for key in parts["inner_training"]["example_ids"]]
            development = [rows[key] for key in parts["development"]["example_ids"]]
            records = [json.loads(line) for line in (args.output_dir / "predictions.jsonl").read_text().splitlines()]
            for fit in report["fits"]:
                if fit["treatment"] == "persistence":
                    continue
                context = fit["settings"]["destination_context"]
                preprocessing = fit_preprocessing(player_rows, training, context)
                self.assertEqual(fit["epochs"], fit["inner_training"]["best_epoch"])
                self.assertEqual(fit["preprocessing"], preprocessing.metadata())
                self.assertEqual(fit["inner_preprocessing"], fit_preprocessing(player_rows, inner, context).metadata())
                self.assertEqual(digest(fit["checkpoint"]), fit["checkpoint_sha256"])
                saved = torch.load(fit["checkpoint"], weights_only=True)
                model = Network(25, 12 if context else 0, fit["settings"]["hidden_size"], encoder="gru")
                model.load_state_dict(saved["state_dict"])
                stored = [r["prediction"] for r in records if r["seed"] == fit["seed"] and r["treatment"] == fit["treatment"]]
                np.testing.assert_allclose(predict_network(model, preprocessing, development), stored)
            with self.assertRaises(FileExistsError):
                run(args)

    def test_rejects_settings_that_differ_from_phase3_selection(self):
        fixture = test_phase2.Phase2Tests()
        fixture.setUp()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = fixture.fixture(root)
            config = json.loads((Path(__file__).resolve().parents[1] / "config" /
                                 "gru_random_split_80_20_diagnostic.json").read_text())
            config["treatments"][0]["hidden_size"] = 24
            config.update(epochs=2, pilot_epochs=1)
            config_path = root / "random.json"
            config_path.write_text(json.dumps(config))
            reference = {"flat_sha256": manifest["outputs"]["flat.jsonl"]["sha256"], "test_2025_evaluated": False,
                         "selected": {"gru_h3_player": {"configuration_index": 1, "selection_score": 0.5, "settings":
                             {"hidden_size": 48, "learning_rate": 0.001, "weight_decay": 0.01}}}, "fits": []}
            (root / "reference.json").write_text(json.dumps(reference))
            args = Namespace(config=config_path, dataset_dir=root, prior_run=root / "reference.json",
                             reference_run=root / "reference.json", output_dir=root / "random")
            with self.assertRaisesRegex(ValueError, "selected Phase 3 GRU"):
                run(args)


if __name__ == "__main__":
    unittest.main()
