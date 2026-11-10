import copy
import json
import sys
import tempfile
import time
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import test_phase2
import test_phase4
from diagnose_rate_outputs import (TaskTransform, evaluation_scales, metrics, prepare_task,
                                   run, train, verify)
from phase2_models import POSITIONS, digest, load_dataset
from player_exposure import source_url
from rate_targets import build, load_labels, source_paths
from test_player_exposure import snapshot


class RateOutputTests(unittest.TestCase):
    def setUp(self):
        self.fixture = test_phase2.Phase2Tests()
        self.fixture.setUp()

    def labels(self, rows):
        labels = {}
        for row in rows:
            games = 5 + int(row["example_id"].split(":")[-1]) % 4
            labels[row["example_id"]] = {"values": [row["targets"][0] / games, row["targets"][1] / games, float(games)],
                                         "mask": [True] * 3, "status": "observed_games"}
        return labels

    def test_task_scaling_uses_training_labels_only_and_rate_scoring_excludes_games(self):
        labels = self.labels(self.fixture.rows)
        transform = TaskTransform().fit(self.fixture.training, labels, "rates_and_games")
        changed = copy.deepcopy(labels)
        for row in self.fixture.validation:
            changed[row["example_id"]]["values"] = [1e9, 1e9, 10]
        self.assertEqual(transform.metadata(), TaskTransform().fit(self.fixture.training, changed, "rates_and_games").metadata())
        scales = evaluation_scales(self.fixture.training, labels)
        values = np.array([labels[row["example_id"]]["values"] for row in self.fixture.validation])
        first = metrics(self.fixture.validation, values, labels, scales)
        values[:, 2] = 1
        second = metrics(self.fixture.validation, values, labels, scales)
        self.assertEqual(first["primary_rate_score"], 0)
        self.assertEqual(second["primary_rate_score"], 0)
        self.assertGreater(second["by_position"]["QB"]["reported_games"]["mae"], 0)
        missing = copy.deepcopy(labels)
        for row in self.fixture.training:
            if row["position"] == "QB":
                missing[row["example_id"]] = {"values": [None] * 3, "mask": [False] * 3}
        with self.assertRaisesRegex(ValueError, "Insufficient complete"):
            evaluation_scales(self.fixture.training, missing)

    def test_totals_control_divides_by_predicted_games_without_outcome_games(self):
        transform = TaskTransform()
        transform.mode, transform.mean, transform.scale = "totals_and_games", np.zeros((4, 3)), np.ones((4, 3))
        predictions = np.tile([200.0, 1500.0, np.log(10)], (len(self.fixture.validation), 1))
        rates = transform.inverse(predictions, self.fixture.validation)
        np.testing.assert_allclose(rates, np.tile([20.0, 150.0, 10.0], (len(rates), 1)))
        # The row's realized labels cannot affect conversion of a forecast.
        rows = copy.deepcopy(self.fixture.validation)
        for row in rows:
            row["targets"] = [1e12, 1e12]
        np.testing.assert_array_equal(transform.inverse(predictions, rows), rates)

    def test_label_builder_checks_outcome_identity_and_retains_unknowns(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = test_phase2.example("QB", 2024, 0)
            row.update(player_id="123", player_name="Test Player", school="Test School")
            (root / "flat.jsonl").write_text(json.dumps(row) + "\n" + json.dumps({"outcome_year": 2025}) + "\n")
            (root / "source.jsonl").write_text(json.dumps(row) + "\n")
            manifest = {"dataset_version": "retrospective-v1", "outputs": {
                name: {"sha256": digest(root / name)} for name in ("flat.jsonl", "source.jsonl")}}
            (root / "manifest.json").write_text(json.dumps(manifest))
            raw = root / "raw"
            raw.mkdir()
            for year in (2021, 2022, 2023, 2024):
                (raw / f"teams_fbs_{year}.json").write_text(json.dumps({"url": f"https://example.com/{year}",
                    "retrieved_at": "2026-11-10T00:00:00+00:00", "records": [{"school": "Test School", "id": 1}]}))
            paths = source_paths(row, raw, root / "empty_history")
            stats = snapshot()
            stats["url"] = source_url(2024, "123")
            stats["record"]["season"]["$ref"] = "https://example.com/seasons/2024"
            stats["record"]["seasonType"]["$ref"] = "https://example.com/seasons/2024/types/3"
            paths[0][0].write_text(json.dumps(stats))
            identity = {"url": paths[1][1], "retrieved_at": stats["retrieved_at"], "http_status": 200,
                        "record": {"id": "123", "fullName": "Test Player", "$ref": "https://example.com/seasons/2024/athletes/123",
                                   "team": {"$ref": "https://example.com/seasons/2024/teams/1?lang=en"}}}
            paths[1][0].write_text(json.dumps(identity))
            review = root / "review.json"
            review.write_text('{"conflicts": []}')
            build(root, raw, root / "empty_history", raw, root / "labels", review)
            _, rows = load_dataset(root)
            _, labels = load_labels(root / "labels", manifest, rows)
            self.assertEqual(labels[row["example_id"]]["values"], [10.0, 75.0, 4.0])
            identity["record"]["team"]["$ref"] = "https://example.com/seasons/2024/teams/2?lang=en"
            paths[1][0].write_text(json.dumps(identity))
            build(root, raw, root / "empty_history", raw, root / "mismatch_labels", review)
            _, unknown = load_labels(root / "mismatch_labels", manifest, rows)
            self.assertEqual(unknown[row["example_id"]]["mask"], [False] * 3)
            self.assertEqual(unknown[row["example_id"]]["status"], "destination_team_disagreement")
            bad = {**row, "outcome_year": 2025}
            with self.assertRaisesRegex(ValueError, "pre-2025"):
                source_paths(bad, raw, raw)

    def test_end_to_end_rate_and_availability_heads_verify_and_detect_corruption(self):
        with tempfile.TemporaryDirectory() as directory, threadpool_limits(limits=1):
            root = Path(directory)
            fixture = test_phase4.Phase4Tests()
            fixture.setUp()
            manifest, rows = fixture.prepare_fixture(root)
            transfer = [row for row in rows.values() if row["cohort"] == "transfer"]
            labels = self.labels(transfer)
            first = transfer[0]["example_id"]
            labels[first] = {"values": [None] * 3, "mask": [False] * 3}
            exposure = {row["example_id"]: {"values": [[6.0, row["history"][index] / 6, row["history"][index + 1] / 6]
                                                       for index in range(0, 6, 2)]} for row in transfer}
            exposure_dir, label_dir = root / "exposure", root / "labels"
            exposure_dir.mkdir()
            label_dir.mkdir()
            (exposure_dir / "exposure.json").write_text(json.dumps(exposure))
            (exposure_dir / "manifest.json").write_text(json.dumps({"dataset_version": "player-exposure-development-v1",
                "base_flat_sha256": manifest["outputs"]["flat.jsonl"]["sha256"], "test_2025_evaluated": False,
                "sources": {}, "exposure_sha256": digest(exposure_dir / "exposure.json")}))
            review = root / "review.json"
            review.write_text('{"conflicts": []}')
            (label_dir / "labels.json").write_text(json.dumps(labels))
            (label_dir / "manifest.json").write_text(json.dumps({"dataset_version": "full-season-rates-development-v1",
                "base_flat_sha256": manifest["outputs"]["flat.jsonl"]["sha256"], "test_2025_evaluated": False,
                "sources": {}, "review": {"path": str(review), "sha256": digest(review)}, "labels_sha256": digest(label_dir / "labels.json")}))
            prior = root / "prior.json"
            prior.write_text(json.dumps({"flat_sha256": manifest["outputs"]["flat.jsonl"]["sha256"], "test_2025_evaluated": False,
                                         "cumulative_development_hours": 0.1, "cumulative_pilot_hours": 0.001}))
            config = json.loads((Path(__file__).resolve().parents[1] / "config/rate_outputs.json").read_text())
            config.update(prior_run=str(prior), pilot_epochs=1, bootstrap_repetitions=20)
            config_path = root / "rate_config.json"
            config_path.write_text(json.dumps(config))
            args = Namespace(config=config_path, dataset_dir=root, exposure_dir=exposure_dir, label_dir=label_dir, output_dir=root / "run")
            result = run(args)
            self.assertEqual(len(result["fits"]), 14)
            self.assertEqual(verify(args.output_dir, root, exposure_dir, label_dir)["verified_checkpoints"], 12)
            self.assertFalse(result["test_2025_evaluated"])
            for fit in result["fits"]:
                if fit["variant"] != "persistence":
                    self.assertEqual(fit["duration"], fit["inner_training"]["best_epoch"])
            training, validation, pre, transform, scales = prepare_task(rows, manifest["folds"]["2023"], 2023, exposure, labels, "rates_and_games", True)
            model, _ = train(config["settings"], pre, transform, training, labels, 0, 2, manifest["config"]["compute_budget"],
                             config["target_weights"], time.perf_counter() + 30)
            self.assertGreater(float(model.heads.weight.grad[2::3].abs().sum()), 0)
            with self.assertRaises(FileExistsError):
                run(args)
            checkpoint = next(fit["checkpoint"] for fit in result["fits"] if "checkpoint" in fit)
            Path(checkpoint).write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "checkpoint hash"):
                verify(args.output_dir, root, exposure_dir, label_dir)


if __name__ == "__main__":
    unittest.main()
