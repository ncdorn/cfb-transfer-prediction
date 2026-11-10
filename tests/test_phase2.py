import copy
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from phase2_models import (POSITIONS, Network, Preprocessor, digest, load_dataset, masked_huber,
                           metrics, partition, persistence, tensor_features, train_network, validate_row)
from run_phase2 import paired_interval, prepare, run_development, run_pilot
from summarize_phase2 import diagnostics
from diagnose_mlp_bias import run as run_bias_diagnostic
from argparse import Namespace
from threadpoolctl import threadpool_limits


def example(position, year, index, cohort="transfer"):
    value = 10.0 + index * 3 + year - 2020
    return {"example_id": f"{cohort}:{position}:{year}:{index}", "player_id": f"{position}:{index}",
            "position": position, "outcome_year": year, "cohort": cohort,
            "history": [value, value * 5] * 3, "history_mask": [True] * 6,
            "season_offsets": [-3, -2, -1], "roster_present": [True] * 3,
            "roster_verified": [True] * 3, "padding_mask": [False] * 3,
            "destination": [value] * 6, "destination_mask": [True] * 6,
            "targets": [value + 1, value * 6], "target_mask": [True, True]}


class Phase2Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.rows = [example(p, y, i) for y in range(2021, 2025) for p in POSITIONS for i in range(12)]
        self.training = [r for r in self.rows if r["outcome_year"] < 2023]
        self.validation = [r for r in self.rows if r["outcome_year"] == 2023]
        self.scales = {p: 10.0 for p in POSITIONS}

    def test_preprocessing_uses_fit_rows_and_preserves_missingness(self):
        preprocessing = Preprocessor().fit(self.training, self.training, 3, True)
        before = copy.deepcopy(preprocessing.metadata())
        missing = copy.deepcopy(self.validation)
        for row in missing:
            row["targets"] = [1e10, 1e10]
            row["history"] = [None] * 6
            row["history_mask"] = [False] * 6
        features = preprocessing.features(missing)
        self.assertTrue(features["missing"].all())
        self.assertTrue(np.isfinite(features["player"]).all())
        self.assertEqual(preprocessing.metadata(), before)
        zero = copy.deepcopy(missing)
        zero[0]["history"][-2:] = [0.0, 0.0]
        zero[0]["history_mask"][-2:] = [True, True]
        self.assertFalse(preprocessing.features(zero)["missing"][0])
        np.testing.assert_array_equal(features["sequence"][0, :, -1], [-3, -2, -1])

    def test_no_unobserved_training_column_is_silently_filled(self):
        for row in self.training:
            row["history"][0] = None
            row["history_mask"][0] = False
        with self.assertRaisesRegex(ValueError, "no observations"):
            Preprocessor().fit(self.training, self.training, 3, False)

    def test_inconsistent_masks_and_nonfinite_features_fail(self):
        row = copy.deepcopy(self.training[0])
        row["history_mask"][0] = False
        with self.assertRaisesRegex(ValueError, "masks disagree"):
            validate_row(row)
        row["history_mask"][0] = True
        row["history"][0] = math.inf
        with self.assertRaisesRegex(ValueError, "masks disagree"):
            validate_row(row)

    def test_primary_score_balances_positions_and_keeps_count_units_separate(self):
        rows = self.validation + [copy.deepcopy(self.validation[0])] * 10
        predictions = np.array([r["targets"] for r in rows])
        predictions[:, 0] += 1e6
        for i, row in enumerate(rows):
            predictions[i, 1] += (POSITIONS.index(row["position"]) + 1) * 10
        result = metrics(rows, predictions, self.scales)
        self.assertEqual(result["primary_score"], 2.5)
        self.assertEqual(result["by_position"]["QB"]["count"]["mae"], 1e6)
        with self.assertRaisesRegex(ValueError, "Invalid evaluation scale"):
            metrics(rows, predictions, {**self.scales, "QB": 0})
        with self.assertRaisesRegex(ValueError, "No evaluation labels"):
            metrics(rows[:1], predictions[:1], self.scales)

    def test_persistence_distinguishes_zero_and_unknown_history(self):
        row = copy.deepcopy(self.validation[0])
        row["history"] = [0, 0, None, None, None, None]
        row["history_mask"] = [True, True, False, False, False, False]
        prediction, medians = persistence(self.training, [row])
        np.testing.assert_array_equal(prediction, [[0, 0]])
        row["history"], row["history_mask"] = [None] * 6, [False] * 6
        prediction, _ = persistence(self.training, [row])
        np.testing.assert_array_equal(prediction, [medians["QB"]])

    def test_loss_masks_unknown_labels_and_all_missing_history_trains(self):
        value = masked_huber(torch.tensor([[1., 1000.]]), torch.zeros(1, 2), torch.tensor([[True, False]]))
        self.assertEqual(value.item(), 0.5)
        for row in self.validation:
            row["history"], row["history_mask"] = [None] * 6, [False] * 6
        preprocessing = Preprocessor().fit(self.training, self.training, 3, True)
        config = {"hidden_size": 8, "learning_rate": 0.001, "weight_decay": 0.01}
        for encoder in ("mlp", "gru"):
            model, log = train_network(config, preprocessing, self.validation, 0, 2, 8, 100000, encoder=encoder)
            self.assertEqual(log["epochs"], 2)
            self.assertTrue(torch.isfinite(model(tensor_features(preprocessing, self.validation))).all())
            self.assertIsNotNone(model.missing_history.grad)
        with self.assertRaisesRegex(ValueError, "cap"):
            train_network(config, preprocessing, self.training, 0, 1, 8, 1)

    def test_depth_is_configurable_and_default_preserves_checkpoint_layout(self):
        preprocessing = Preprocessor().fit(self.training, self.training, 1, True)
        features = tensor_features(preprocessing, self.validation)
        torch.manual_seed(0)
        default = Network(11, 12, 8)
        torch.manual_seed(0)
        explicit = Network(11, 12, 8, fusion_hidden_layers=1, player_hidden_layers=2)
        for key, value in default.state_dict().items():
            torch.testing.assert_close(value, explicit.state_dict()[key], rtol=0, atol=0)
        self.assertEqual(set(default.fusion.state_dict()), {"0.weight", "0.bias"})
        counts = []
        for depth in (1, 2, 3, 4):
            model = Network(11, 12, 8, fusion_hidden_layers=depth)
            self.assertEqual(sum(isinstance(layer, torch.nn.Linear) for layer in model.fusion), depth)
            self.assertEqual(model(features).shape, (len(self.validation), 2))
            counts.append(sum(p.numel() for p in model.parameters()))
        self.assertTrue(all(b > a for a, b in zip(counts, counts[1:])))
        for depth in (0, -1, 1.5, True):
            with self.assertRaisesRegex(ValueError, "positive integer"):
                Network(11, 12, 8, fusion_hidden_layers=depth)
        model, _ = train_network({"hidden_size": 8, "learning_rate": 0.001, "weight_decay": 0.01,
                                  "fusion_hidden_layers": 3}, preprocessing, self.training, 0, 1, 64, 100000)
        self.assertEqual(len(model.fusion), 6)
        shallow, _ = train_network({"hidden_size": 8, "learning_rate": 0.001, "weight_decay": 0.01,
                                    "player_hidden_layers": 1}, preprocessing, self.training, 0, 1, 64, 100000)
        self.assertEqual(len(shallow.player_encoder), 2)
        self.assertEqual(len(shallow.fusion), 2)
        self.assertEqual(shallow(features).shape, (len(self.validation), 2))
        for depth in (0, -1, 1.5, True):
            with self.assertRaisesRegex(ValueError, "positive integer"):
                Network(11, 12, 8, player_hidden_layers=depth)

    def test_bootstrap_is_paired_and_retains_athlete_clusters(self):
        folds = {2023: {"rows": self.validation}, 2024: {"rows": [r for r in self.rows if r["outcome_year"] == 2024]}}
        reference = {year: np.ones(len(fold["rows"])) for year, fold in folds.items()}
        model = {year: values + 0.25 for year, values in reference.items()}
        result = paired_interval(folds, reference, model, 20)
        self.assertEqual(result["difference"], 0.25)
        self.assertEqual(result["athlete_bootstrap_95_percentile_interval"], [0.25, 0.25])

    def fixture(self, root):
        rows = self.rows + [example(p, y, i, "same_school") for y in range(2019, 2024)
                            for p in POSITIONS for i in range(3)]
        folds = {}
        for year in (2023, 2024):
            partitions = {
                "transfer_train": [r for r in rows if r["cohort"] == "transfer" and r["outcome_year"] < year],
                "heldout": [r for r in rows if r["cohort"] == "transfer" and r["outcome_year"] == year],
                "internal_transfer_train": [r for r in rows if r["cohort"] == "transfer" and r["outcome_year"] < year - 1],
                "internal_transfer_validation": [r for r in rows if r["cohort"] == "transfer" and r["outcome_year"] == year - 1],
                "pretraining": [r for r in rows if r["cohort"] == "same_school" and r["outcome_year"] < year],
                "internal_pretraining": [r for r in rows if r["cohort"] == "same_school" and r["outcome_year"] < year - 1]}
            folds[str(year)] = {"partitions": {k: [r["example_id"] for r in v] for k, v in partitions.items()},
                               "evaluation_yards_scales_ddof0": self.scales,
                               "internal_evaluation_yards_scales_ddof0": self.scales,
                               "counts": {k: {"rows": len(v)} for k, v in partitions.items()}}
        # An intentionally unusable reserved test record verifies that it never reaches model code.
        (root / "flat.jsonl").write_text("\n".join(json.dumps(r) for r in rows + [{"outcome_year": 2025}]) + "\n")
        manifest = {"dataset_version": "retrospective-v1", "outputs": {"flat.jsonl": {"sha256": digest(root / "flat.jsonl")}},
                    "folds": folds, "config": {"seeds": [0, 1, 2], "compute_budget": {
                        "max_configurations_per_architecture": 3, "batch_size": 64,
                        "max_parameters_per_model": 100000, "max_transfer_epochs": 2,
                        "pilot_device_hours": 0.5, "development_device_hours": 12}},
                    "compute_estimate": {"required_matrix_development_optimizer_step_ceiling": 100,
                                         "required_matrix_final_optimizer_step_ceiling": 10}}
        (root / "manifest.json").write_text(json.dumps(manifest))
        config = json.loads((Path(__file__).resolve().parents[1] / "config/phase2.json").read_text())
        for family in ("ridge", "boosted_tree", "mlp"):
            config[family] = config[family][:1]
        config.update(tree_max_iterations=2, pilot_epochs=1, bootstrap_repetitions=10)
        (root / "config.json").write_text(json.dumps(config))
        return manifest

    def test_chronological_inner_scaling_and_integrity_guards(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root)
            manifest, rows = load_dataset(root)
            fold = manifest["folds"]["2023"]
            _, _, preprocessing, _ = prepare(rows, fold, 2023, 3, True, True, True)
            self.assertTrue(all(rows[key]["outcome_year"] < 2022 for key in preprocessing.fit_player_ids))
            self.assertTrue(all(rows[key]["outcome_year"] < 2022 for key in preprocessing.fit_destination_ids))
            with self.assertRaisesRegex(ValueError, "Temporal boundary"):
                partition(rows, fold, "transfer_train", 2022)
            with (root / "flat.jsonl").open("a") as stream:
                stream.write("{}\n")
            with self.assertRaisesRegex(ValueError, "hash"):
                load_dataset(root)

    def test_complete_development_smoke_test_without_reserved_test(self):
        with tempfile.TemporaryDirectory() as directory, threadpool_limits(limits=1):
            root = Path(directory)
            self.fixture(root)
            args = Namespace(config=root / "config.json", dataset_dir=root, output_dir=root / "pilot")
            run_pilot(args)
            args.pilot = args.output_dir / "pilot.json"
            args.output_dir = root / "development"
            run_development(args)
            result = json.loads((args.output_dir / "run.json").read_text())
            self.assertEqual(len(result["selected"]), 12)
            self.assertFalse(result["test_2025_evaluated"])
            self.assertEqual({fit["year"] for fit in result["fits"]}, {2023, 2024})
            self.assertEqual(len(result["comparisons"]), 15)
            self.assertTrue((args.output_dir / "summary.md").is_file())
            first = next(fit for fit in result["fits"] if fit["variant"].startswith("mlp"))
            checkpoint = torch.load(first["checkpoint"], weights_only=True)
            preprocessing = Preprocessor()
            for key, value in checkpoint["preprocessing"].items():
                setattr(preprocessing, key, np.array(value) if key.endswith(("_mean", "_scale")) and value is not None else value)
            features = preprocessing.features(self.validation)
            model = Network(features["player"].shape[1], features["destination"].shape[1], checkpoint["settings"]["hidden_size"])
            model.load_state_dict(checkpoint["state_dict"])
            model.eval()
            predictions = preprocessing.inverse(model(tensor_features(preprocessing, self.validation)).detach().numpy(), self.validation)
            records = [json.loads(line) for line in (args.output_dir / "predictions.jsonl").read_text().splitlines()]
            saved = [r["prediction"] for r in records if r["variant"] == first["variant"] and
                     r["year"] == first["year"] and r["seed"] == first["seed"]]
            np.testing.assert_allclose(predictions, saved)
            report = diagnostics(args.output_dir, root)
            self.assertEqual(len(report["variants"]), 13)
            self.assertEqual(report["variants"]["mlp_h1_destination"]["2023"][0]["history_slices"]["two_or_more"]["rows"], 0)
            baseline_hash = digest(args.output_dir / "run.json")
            bias_config = json.loads((Path(__file__).resolve().parents[1] / "config/mlp_bias_diagnostic.json").read_text())
            bias_config.update(epochs=2, pilot_epochs=1, bootstrap_repetitions=10)
            (root / "bias_config.json").write_text(json.dumps(bias_config))
            bias_args = Namespace(config=root / "bias_config.json", dataset_dir=root,
                                  baseline_dir=args.output_dir, output_dir=root / "bias")
            bias_report = run_bias_diagnostic(bias_args)
            self.assertEqual(len(bias_report["fits"]), 24)
            self.assertEqual(len(bias_report["summary"]), 4)
            self.assertFalse(bias_report["test_2025_evaluated"])
            self.assertEqual(digest(args.output_dir / "run.json"), baseline_hash)
            for fit in bias_report["fits"]:
                if fit["treatment"] != "baseline":
                    self.assertEqual(fit["epochs"], 2)
                    self.assertLessEqual(fit["training_log"]["parameters"], 100000)
            with self.assertRaises(FileExistsError):
                run_bias_diagnostic(bias_args)
            depth_config = json.loads((Path(__file__).resolve().parents[1] / "config/mlp_depth_diagnostic.json").read_text())
            depth_config.update(epochs=2, pilot_epochs=1, bootstrap_repetitions=10, early_stopping_patience=1)
            (root / "depth_config.json").write_text(json.dumps(depth_config))
            depth_args = Namespace(config=root / "depth_config.json", dataset_dir=root, baseline_dir=args.output_dir,
                                   output_dir=root / "depth", prior_run=bias_args.output_dir / "run.json")
            depth_report = run_bias_diagnostic(depth_args)
            self.assertEqual(len(depth_report["fits"]), 24)
            self.assertEqual(depth_report["budget_revision"]["prior_cap"], 6)
            self.assertEqual(depth_report["budget_revision"]["revised_cap"], 9)
            self.assertGreater(depth_report["cumulative_development_hours"], bias_report["cumulative_development_hours"])
            self.assertEqual(digest(args.output_dir / "run.json"), baseline_hash)
            for fit in depth_report["fits"]:
                if fit["treatment"] != "baseline":
                    self.assertEqual(fit["epochs"], fit["inner_training"]["best_epoch"])
                    self.assertEqual(fit["inner_preprocessing"]["fit_player_partition"], "internal_pretraining")
                    self.assertEqual(fit["inner_preprocessing"]["fit_destination_partition"], "internal_transfer_train")
                    checkpoint = torch.load(fit["checkpoint"], weights_only=True)
                    model = Network(11, 12, checkpoint["settings"]["hidden_size"],
                                    fusion_hidden_layers=checkpoint["settings"]["fusion_hidden_layers"])
                    model.load_state_dict(checkpoint["state_dict"])
            shallow_config = json.loads((Path(__file__).resolve().parents[1] / "config/mlp_two_layer_diagnostic.json").read_text())
            shallow_config.update(epochs=2, pilot_epochs=1, bootstrap_repetitions=10, early_stopping_patience=1)
            (root / "shallow_config.json").write_text(json.dumps(shallow_config))
            shallow_args = Namespace(config=root / "shallow_config.json", dataset_dir=root, baseline_dir=args.output_dir,
                                     output_dir=root / "shallow", prior_run=depth_args.output_dir / "run.json")
            shallow_report = run_bias_diagnostic(shallow_args)
            self.assertEqual(len(shallow_report["fits"]), 12)
            self.assertEqual(shallow_report["budget_revision"]["prior_cap"], 9)
            self.assertEqual(shallow_report["budget_revision"]["revised_cap"], 10)
            self.assertEqual(digest(args.output_dir / "run.json"), baseline_hash)
            for fit in shallow_report["fits"]:
                if fit["treatment"] == "two_hidden_layers":
                    self.assertEqual(fit["epochs"], fit["inner_training"]["best_epoch"])
                    checkpoint = torch.load(fit["checkpoint"], weights_only=True)
                    model = Network(11, 12, checkpoint["settings"]["hidden_size"], player_hidden_layers=1)
                    model.load_state_dict(checkpoint["state_dict"])
            with self.assertRaises(FileExistsError):
                run_development(args)


if __name__ == "__main__":
    unittest.main()
