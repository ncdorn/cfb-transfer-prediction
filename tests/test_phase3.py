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

import test_phase2
from phase2_models import (Network, Preprocessor, digest, load_dataset, masked_huber,
                           metrics, predict_network, tensor_features, train_network)
from run_phase2 import prepare, run_development as run_baselines, run_pilot as pilot_baselines
from run_phase3 import (history_depth, predict_reversed, reference_errors, restore_checkpoint,
                        run_development, run_pilot, setup)
from summarize_phase3 import summarize


class Phase3Tests(unittest.TestCase):
    def setUp(self):
        self.fixture = test_phase2.Phase2Tests()
        self.fixture.setUp()

    def test_gru_handles_calendar_gaps_variable_lengths_and_missing_targets(self):
        training = self.fixture.training
        validation = copy.deepcopy(self.fixture.validation)
        for row in validation:
            row["history"][2:4] = [None, None]
            row["history_mask"][2:4] = [False, False]
            row["roster_present"][1] = row["roster_verified"][1] = False
            row["targets"][0], row["target_mask"][0] = None, False
        preprocessing = Preprocessor().fit(training, training, 3, True)
        features = tensor_features(preprocessing, validation)
        self.assertTrue(torch.equal(features["sequence"][0, :, -1], torch.tensor([-3., -2., -1.])))
        self.assertEqual(features["sequence"][0, 1, :6].count_nonzero(), 0)
        self.assertEqual(history_depth(validation[0]), 2)
        config = {"hidden_size": 8, "learning_rate": 0.001, "weight_decay": 0.01}
        model, log = train_network(config, preprocessing, validation, 0, 2, 16, 100000, encoder="gru")
        self.assertEqual(log["epochs"], 2)
        for length in (1, 2, 3):
            shortened = {**features, "sequence": features["sequence"][:, -length:]}
            self.assertEqual(model(shortened).shape, (len(validation), 2))
            self.assertTrue(torch.isfinite(model(shortened)).all())
        prediction = torch.tensor([[2., 999.]], requires_grad=True)
        loss = masked_huber(prediction, torch.zeros(1, 2), torch.tensor([[True, False]]))
        loss.backward()
        self.assertEqual(prediction.grad[0, 1], 0)
        with self.assertRaisesRegex(ValueError, "no observed targets"):
            masked_huber(prediction, torch.zeros(1, 2), torch.zeros(1, 2, dtype=torch.bool))

    def test_missing_history_is_learned_and_order_reverses_complete_tokens(self):
        preprocessing = Preprocessor().fit(self.fixture.training, self.fixture.training, 3, True)
        rows = copy.deepcopy(self.fixture.validation)
        rows[0]["history"], rows[0]["history_mask"] = [None] * 6, [False] * 6
        features = tensor_features(preprocessing, rows)
        torch.manual_seed(0)
        model = Network(25, 12, 8, encoder="gru")
        normal = model(features)
        reversed_features = {**features, "sequence": features["sequence"].flip(1)}
        expected = preprocessing.inverse(model(reversed_features).detach().numpy(), rows)
        np.testing.assert_array_equal(predict_reversed(model, preprocessing, rows), expected)
        torch.testing.assert_close(normal[0], model(reversed_features)[0], rtol=0, atol=0)
        normal.sum().backward()
        self.assertGreater(model.missing_history.grad.abs().sum(), 0)
        self.assertGreater(model.player_encoder.weight_ih_l0.grad.abs().sum(), 0)
        self.assertGreater(model.destination_encoder[0].weight.grad.abs().sum(), 0)
        before = preprocessing.features(rows)["sequence"]
        np.testing.assert_array_equal(before, features["sequence"].numpy())

    def test_predeclared_capacity_and_optimizer_grid_match_mlp(self):
        root = Path(__file__).resolve().parents[1]
        phase2 = json.loads((root / "config/phase2.json").read_text())
        phase3 = json.loads((root / "config/phase3.json").read_text())
        self.assertEqual(len(phase3["gru"]), len(phase2["mlp"]))
        for mlp, gru in zip(phase2["mlp"], phase3["gru"]):
            for key in ("learning_rate", "weight_decay"):
                self.assertEqual(mlp[key], gru[key])
            for destination in (0, 12):
                mlp_size = sum(p.numel() for p in Network(25, destination, mlp["hidden_size"]).parameters())
                gru_size = sum(p.numel() for p in Network(25, destination, gru["hidden_size"], "gru").parameters())
                self.assertLess(abs(gru_size / mlp_size - 1), 0.15)

    def test_development_roundtrip_integrity_and_chronological_boundaries(self):
        with tempfile.TemporaryDirectory() as directory, threadpool_limits(limits=1):
            root = Path(directory)
            for row in self.fixture.rows:
                index = int(row["example_id"].rsplit(":", 1)[1])
                for slot in range(3):
                    if index == 0 or (index == 1 and slot < 2) or (index == 2 and slot == 1):
                        row["history"][slot * 2:slot * 2 + 2] = [None, None]
                        row["history_mask"][slot * 2:slot * 2 + 2] = [False, False]
            self.fixture.fixture(root)
            baseline_args = Namespace(config=root / "config.json", dataset_dir=root, output_dir=root / "baseline_pilot")
            pilot_baselines(baseline_args)
            prior_pilot = baseline_args.output_dir / "pilot.json"
            baseline_args.pilot = prior_pilot
            baseline_args.output_dir = root / "baseline"
            run_baselines(baseline_args)
            baseline_hash = digest(baseline_args.output_dir / "run.json")
            config = json.loads((Path(__file__).resolve().parents[1] / "config/phase3.json").read_text())
            config.update(gru=config["gru"][:1], pilot_epochs=1, bootstrap_repetitions=10)
            (root / "phase3.json").write_text(json.dumps(config))
            args = Namespace(config=root / "phase3.json", dataset_dir=root, baseline_dir=baseline_args.output_dir,
                             prior_run=baseline_args.output_dir / "run.json", prior_pilot=prior_pilot,
                             output_dir=root / "pilot")
            pilot = run_pilot(args)
            self.assertGreater(pilot["cumulative_pilot_hours"], 0)
            self.assertEqual(pilot["measurements"][0]["parameters"], 3320)
            args.pilot = args.output_dir / "pilot.json"
            args.output_dir = root / "development"
            original = args.config.read_text()
            args.config.write_text(original + "\n")
            with self.assertRaisesRegex(ValueError, "Rerun the pilot"):
                run_development(args)
            self.assertFalse(args.output_dir.exists())
            args.config.write_text(original)
            result = run_development(args)
            self.assertEqual(len(result["fits"]), 12)
            self.assertEqual(len(result["selected"]), 2)
            self.assertEqual(len(result["comparisons"]), 5)
            self.assertEqual(len(result["order_diagnostic"]["fits"]), 12)
            self.assertFalse(result["test_2025_evaluated"])
            self.assertEqual({f["year"] for f in result["fits"]}, {2023, 2024})
            baseline = json.loads((args.baseline_dir / "run.json").read_text())
            self.assertGreater(result["cumulative_development_hours"], baseline["development_device_hours"])
            self.assertEqual(digest(args.baseline_dir / "run.json"), baseline_hash)
            manifest, rows = load_dataset(root)
            predictions = [json.loads(line) for line in (args.output_dir / "predictions.jsonl").read_text().splitlines()]
            order_predictions = [json.loads(line) for line in (args.output_dir / "order_predictions.jsonl").read_text().splitlines()]
            for fit in result["fits"]:
                year = fit["year"]
                context = fit["variant"].endswith("destination")
                training, heldout, preprocessing, scales = prepare(rows, manifest["folds"][str(year)], year, 3, context, True)
                model = restore_checkpoint(fit)
                actual = predict_network(model, preprocessing, heldout)
                records = [r for r in predictions if all(r[key] == fit[key] for key in
                           ("variant", "configuration_index", "year", "seed"))]
                self.assertEqual([r["example_id"] for r in records], [r["example_id"] for r in heldout])
                np.testing.assert_array_equal(actual, [r["prediction"] for r in records])
                self.assertEqual(metrics(heldout, actual, scales), fit["metrics"])
                if fit["configuration_index"] == result["selected"][fit["variant"]]["configuration_index"]:
                    subset = [row for row in heldout if history_depth(row) >= 2]
                    self.assertLess(len(subset), len(heldout))
                    reversed_records = [r for r in order_predictions if all(r[key] == fit[key] for key in
                                        ("variant", "configuration_index", "year", "seed"))]
                    self.assertEqual([r["example_id"] for r in reversed_records], [r["example_id"] for r in subset])
                    np.testing.assert_array_equal(predict_reversed(model, preprocessing, subset),
                                                  [r["prediction"] for r in reversed_records])
                self.assertEqual(fit["duration"], fit["inner_training"]["best_epoch"])
                inner = fit["inner_preprocessing"]
                self.assertEqual(inner["fit_player_partition"], "internal_pretraining")
                self.assertEqual(inner["fit_destination_partition"], "internal_transfer_train" if context else None)
                eligible = manifest["folds"][str(year)]["partitions"]["internal_pretraining"]
                self.assertTrue(all(rows[key]["outcome_year"] < year - 1 for key in eligible))
            self.assertTrue((args.output_dir / "summary.md").is_file())
            self.assertTrue((args.output_dir / "diagnostics.json").is_file())
            capacity = summarize(args.output_dir, args.baseline_dir, root)
            self.assertEqual(capacity["verified_gru_checkpoints"], 12)
            self.assertEqual(len(capacity["comparisons"]), 2)
            self.assertFalse(capacity["test_2025_evaluated"])
            with self.assertRaises(FileExistsError):
                run_development(args)
            args.output_dir = root / "guard"
            bad = {**config, "development_years": [2024, 2025]}
            args.config.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, "frozen years"):
                setup(args)
            args.config.write_text(original)
            (args.baseline_dir / "predictions.jsonl").write_text("{}\n")
            with self.assertRaisesRegex(ValueError, "predictions hash mismatch"):
                reference_errors(args, baseline, manifest, rows)
            checkpoint = Path(result["fits"][0]["checkpoint"])
            checkpoint.write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "Checkpoint hash mismatch"):
                restore_checkpoint(result["fits"][0])


if __name__ == "__main__":
    unittest.main()
