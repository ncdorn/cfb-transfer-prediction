import copy
import json
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import test_phase2
import test_phase4_finetuning
from diagnose_phase4_finetuning import run as run_optimizer
from diagnose_player_exposure import run, verify
from phase2_models import Network, digest, load_dataset, predict_network, train_network
from player_exposure import (ExposurePreprocessor, build, fetch, history_trends, load_exposure,
                             parse_record, requests_for, source_url)


def snapshot(games=4, count=40, yards=300):
    return {"url": source_url(2023, "123"), "retrieved_at": "2026-11-10T10:00:00+00:00", "http_status": 200,
            "record": {"season": {"$ref": "https://example.com/seasons/2023"},
                       "athlete": {"$ref": "https://example.com/athletes/123"},
                       "seasonType": {"$ref": "https://example.com/seasons/2023/types/3"},
                       "splits": {"categories": [
                           {"name": "general", "stats": [{"name": "gamesPlayed", "value": games}]},
                           {"name": "passing", "stats": [{"name": "passingAttempts", "value": count},
                                                            {"name": "passingYards", "value": yards}]}]}}}


class PlayerExposureTests(unittest.TestCase):
    def setUp(self):
        self.fixture = test_phase2.Phase2Tests()
        self.fixture.setUp()

    def test_full_season_rates_use_matching_totals_and_unknowns_stay_unknown(self):
        values, reason = parse_record(snapshot(), 2023, "123", "QB")
        self.assertEqual(values, [4.0, 10.0, 75.0])
        self.assertEqual(reason, "observed_games")
        values, reason = parse_record(snapshot(0, 0, 0), 2023, "123", "QB")
        self.assertEqual(values, [None] * 3)
        self.assertEqual(reason, "zero_games_without_participation_evidence")
        values, reason = parse_record(snapshot(0, 10, 100), 2023, "123", "QB")
        self.assertEqual(values, [None] * 3)
        self.assertEqual(reason, "zero_games_conflicts_with_production")
        missing = snapshot()
        missing.update(http_status=404, record=None)
        self.assertEqual(parse_record(missing, 2023, "123", "QB")[0], [None] * 3)
        with self.assertRaisesRegex(ValueError, "games played"):
            parse_record(snapshot(4.5), 2023, "123", "QB")
        bad = snapshot()
        bad["record"]["season"]["$ref"] = "https://example.com/seasons/2024"
        with self.assertRaisesRegex(ValueError, "reference mismatch"):
            parse_record(bad, 2023, "123", "QB")

    def exposure(self, rows):
        return {row["example_id"]: {"values": [[4.0, row["history"][i] / 4, row["history"][i + 1] / 4]
                                               for i in range(0, 6, 2)]} for row in rows}

    def test_fold_local_scaling_masks_and_equal_width_controls(self):
        exposure = self.exposure(self.fixture.rows)
        preprocessors = {}
        for mode in ("masked_exposure", "games", "games_and_totals", "games_and_rates"):
            pre = ExposurePreprocessor().fit(self.fixture.training, self.fixture.training, 3, False)
            pre.fit_exposure(self.fixture.training, exposure, mode)
            preprocessors[mode] = pre
            features = pre.features(self.fixture.validation)
            self.assertEqual(features["sequence"].shape[2], 13)
            self.assertEqual(features["player"].shape[1], 43)
            if mode == "masked_exposure":
                self.assertFalse(features["sequence"][:, :, 7:].any())
            if mode == "games":
                self.assertFalse(features["sequence"][:, :, 8:10].any())
                self.assertFalse(features["sequence"][:, :, 11:].any())
        original = preprocessors["games_and_rates"].metadata()
        changed = copy.deepcopy(exposure)
        for row in self.fixture.validation:
            changed[row["example_id"]]["values"] = [[10000.0] * 3] * 3
        other = ExposurePreprocessor().fit(self.fixture.training, self.fixture.training, 3, False)
        other.fit_exposure(self.fixture.training, changed, "games_and_rates")
        self.assertEqual(original, other.metadata())
        self.assertNotIn("exposure", original)
        first = self.fixture.validation[0]["example_id"]
        preprocessors["games_and_rates"].exposure[first]["values"] = [[None] * 3] * 3
        features = preprocessors["games_and_rates"].features(self.fixture.validation)
        self.assertTrue(np.isfinite(features["sequence"]).all())
        self.assertFalse(features["sequence"][0, :, 7:].any())

    def test_dynamic_gru_inputs_train_and_backpropagate_into_new_channels(self):
        exposure = self.exposure(self.fixture.rows)
        pre = ExposurePreprocessor().fit(self.fixture.training, self.fixture.training, 3, False)
        pre.fit_exposure(self.fixture.training, exposure, "games_and_rates")
        settings = {"hidden_size": 8, "learning_rate": 0.001, "weight_decay": 0.01}
        model, _ = train_network(settings, pre, self.fixture.training, 0, 2, 64, 100000, encoder="gru")
        self.assertEqual(model.player_encoder.input_size, 13)
        self.assertGreater(float(model.player_encoder.weight_ih_l0.grad[:, 7:].abs().sum()), 0)
        self.assertEqual(predict_network(model, pre, self.fixture.validation).shape, (len(self.fixture.validation), 2))
        self.assertEqual(Network(25, 0, 8, "gru").player_encoder.input_size, 7)

    def test_requests_require_pre_cutoff_verified_history(self):
        rows = [{"player_id": "123", "outcome_year": 2024,
                 "history": [{"year": 2023, "roster_verified": True, "observed_mask": [True, True]}]}]
        self.assertEqual(requests_for(rows), [(2023, "123")])
        rows[0]["history"][0]["year"] = 2024
        with self.assertRaisesRegex(ValueError, "boundary"):
            requests_for(rows)

    def test_fetch_records_no_content_without_parsing_or_manufacturing_zero(self):
        rows = [{"player_id": "123", "outcome_year": 2024,
                 "history": [{"year": 2023, "roster_verified": True, "observed_mask": [True, True]}]}]
        with tempfile.TemporaryDirectory() as directory, patch("player_exposure.source_rows", return_value=(None, None, rows)), patch("player_exposure.urlopen") as request:
            response = request.return_value.__enter__.return_value
            response.status = 204
            root = Path(directory)
            fetch(root, root / "raw", 1, workers=1)
            saved = json.loads((root / "raw/2023_123.json").read_text())
            self.assertEqual(saved["http_status"], 204)
            self.assertIsNone(saved["record"])
            response.read.assert_not_called()
            self.assertEqual(parse_record(saved, 2023, "123", "QB")[0], [None] * 3)

    def test_explicit_curl_transport_saves_the_same_source_contract(self):
        rows = [{"player_id": "123", "outcome_year": 2024,
                 "history": [{"year": 2023, "roster_verified": True, "observed_mask": [True, True]}]}]
        with tempfile.TemporaryDirectory() as directory, patch("player_exposure.source_rows", return_value=(None, None, rows)), patch("player_exposure.subprocess.run") as request:
            request.return_value.stdout = json.dumps(snapshot()["record"]).encode() + b"\n200"
            root = Path(directory)
            fetch(root, root / "raw", 1, workers=1, transport="curl")
            saved = json.loads((root / "raw/2023_123.json").read_text())
            self.assertEqual(saved["transport"], "curl")
            self.assertEqual(parse_record(saved, 2023, "123", "QB")[0], [4.0, 10.0, 75.0])
            request.return_value.stdout = b"service error\n503"
            with self.assertRaisesRegex(RuntimeError, "HTTP 503"):
                fetch(root, root / "failed_raw", 1, workers=1, transport="curl")
            self.assertEqual(request.call_count, 2)
            self.assertFalse((root / "failed_raw/2023_123.json").exists())

    def test_build_preserves_targets_and_separates_full_season_rates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = test_phase2.example("QB", 2024, 0)
            row["player_id"] = "123"
            flat = root / "flat.jsonl"
            flat.write_text(json.dumps(row) + "\n")
            source = {**row, "history": [{"year": year, "roster_verified": True, "observed_mask": [True, True]}
                                          for year in (2021, 2022, 2023)]}
            source_path = root / "source.jsonl"
            source_path.write_text(json.dumps(source) + "\n")
            manifest = {"dataset_version": "retrospective-v1", "outputs": {
                name: {"sha256": digest(root / name)} for name in ("flat.jsonl", "source.jsonl")}}
            (root / "manifest.json").write_text(json.dumps(manifest))
            raw = root / "raw"
            raw.mkdir()
            for year in (2021, 2022, 2023):
                record = snapshot()
                record["url"] = source_url(year, "123")
                record["record"]["season"]["$ref"] = f"https://example.com/seasons/{year}"
                record["record"]["seasonType"]["$ref"] = f"https://example.com/seasons/{year}/types/3"
                (raw / f"{year}_123.json").write_text(json.dumps(record))
            before = digest(flat)
            result = build(root, raw, root / "exposure")
            self.assertEqual(result["rows"], 1)
            self.assertEqual(digest(flat), before)
            _, rows = load_dataset(root)
            _, exposure = load_exposure(root / "exposure", manifest, rows)
            self.assertEqual(exposure[row["example_id"]]["values"], [[4.0, 10.0, 75.0]] * 3)
            review = root / "review.json"
            review.write_text(json.dumps({"conflicts": [{"season": 2021, "player_id": "123", "reported_games": 4,
                                                        "verified_games": 6, "resolution": "mask_games_and_rates"}]}))
            build(root, raw, root / "reviewed_exposure", review)
            _, reviewed = load_exposure(root / "reviewed_exposure", manifest, rows)
            self.assertEqual(reviewed[row["example_id"]]["values"][0], [None] * 3)
            self.assertEqual(reviewed[row["example_id"]]["values"][1:], [[4.0, 10.0, 75.0]] * 2)
            with self.assertRaises(FileExistsError):
                build(root, raw, root / "exposure")
            with self.assertRaises(FileNotFoundError):
                build(root, root / "missing_raw", root / "missing_build")
            (raw / "2021_123.json").write_text("corrupt")
            with self.assertRaisesRegex(ValueError, "raw-source hash"):
                load_exposure(root / "exposure", manifest, rows)

    def test_trends_distinguish_lower_exposure_from_lower_rate_without_monotonicity(self):
        rows = [{"example_id": "a", "player_id": "123", "position": "QB",
                 "history": [{"year": 2021}, {"year": 2022}, {"year": 2023}]}]
        exposure = {"a": {"values": [[12, 20, 100], [4, 20, 100], [8, 20, 80]]}}
        trends = history_trends(rows + rows, exposure)["by_position"]["QB"]
        all_observed = trends["all_observed"]
        self.assertEqual(all_observed["transitions"], 2)
        self.assertEqual(all_observed["season_declines_with_stable_or_higher_rate"], 1)
        self.assertEqual(all_observed["yards_per_game_decline_fraction"], 0.5)
        self.assertEqual(trends["both_seasons_at_least_7_games"]["transitions"], 0)

    def test_complete_run_preserves_control_and_verifies_all_checkpoints(self):
        with tempfile.TemporaryDirectory() as directory, threadpool_limits(limits=1):
            root = Path(directory)
            helper = test_phase4_finetuning.FineTuningTests()
            helper.setUp()
            source_args = helper.prepare_runs(root)
            reference = run_optimizer(source_args)
            manifest, rows = load_dataset(root)
            exposure = self.exposure([r for r in rows.values() if r["cohort"] == "transfer"])
            exposure_dir = root / "exposure"
            exposure_dir.mkdir()
            (exposure_dir / "exposure.json").write_text(json.dumps(exposure))
            exposure_manifest = {"dataset_version": "player-exposure-development-v1", "base_flat_sha256": manifest["outputs"]["flat.jsonl"]["sha256"],
                                 "test_2025_evaluated": False, "sources": {},
                                 "exposure_sha256": digest(exposure_dir / "exposure.json")}
            (exposure_dir / "manifest.json").write_text(json.dumps(exposure_manifest))
            variant = "gru_scratch_slow_h3_player"
            settings = reference["selected"][variant]["settings"]
            frozen = {"models": {"gru_scratch_h3_player": {"settings": settings}},
                      "test_2025_evaluated": False, "flat_sha256": reference["flat_sha256"]}
            frozen_path = root / "frozen.json"
            frozen_path.write_text(json.dumps(frozen))
            repo = Path(__file__).resolve().parents[1]
            config = json.loads((repo / "config/player_exposure.json").read_text())
            config.update(settings=settings, pilot_epochs=1, bootstrap_repetitions=20,
                          prior_run=str(source_args.output_dir / "run.json"), frozen_contract=str(frozen_path),
                          reference_run=str(source_args.output_dir / "run.json"), reference_variant=variant, reference_configuration_index=0)
            config_path = root / "exposure_config.json"
            config_path.write_text(json.dumps(config))
            args = Namespace(config=config_path, dataset_dir=root, exposure_dir=exposure_dir, output_dir=root / "experiment")
            result = run(args)
            self.assertEqual(len(result["fits"]), 30)
            self.assertEqual(verify(args.output_dir, root, exposure_dir)["verified_transfer_checkpoints"], 30)
            self.assertFalse(result["test_2025_evaluated"])
            self.assertTrue(all(fit["sequence_size"] == (7 if fit["variant"] == "baseline" else 13) for fit in result["fits"]))
            with self.assertRaises(FileExistsError):
                run(args)
            original = json.loads((exposure_dir / "exposure.json").read_text())
            original.pop(next(iter(original)))
            (exposure_dir / "exposure.json").write_text(json.dumps(original))
            exposure_manifest["exposure_sha256"] = digest(exposure_dir / "exposure.json")
            (exposure_dir / "manifest.json").write_text(json.dumps(exposure_manifest))
            with self.assertRaisesRegex(ValueError, "drops eligible"):
                load_exposure(exposure_dir, manifest, rows)


if __name__ == "__main__":
    unittest.main()
