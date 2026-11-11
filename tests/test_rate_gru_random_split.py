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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from diagnose_rate_gru_random_split import run, split_partitions
from phase2_models import POSITIONS, digest
from rate_models import RatePreprocessor, TargetTransform, build_network, predict_rates

ATHLETES = 12


def row(cohort, position, index, year):
    value = 2.0 + index + (year - 2015) * 0.5 + POSITIONS.index(position)
    games = 4 + (index + year) % 9
    slot = [value * games, value * 5 * games, games, value, value * 5]
    return {"example_id": f"{cohort}:{position}:{index}:{year}", "cohort": cohort, "player_id": f"{position}{index}",
            "outcome_year": year, "position": position, "season_offsets": [-3, -2, -1],
            "roster_present": [True] * 3, "roster_verified": [True] * 3, "padding_mask": [False] * 3,
            "destination": [value + i for i in range(6)], "destination_mask": [True] * 6,
            "history": slot * 3, "history_mask": [True] * 15, "targets": [value + 1, value * 5 + 3, games],
            "target_mask": [True, True, True], "totals": [value * games, value * 5 * games], "totals_mask": [True, True],
            "numerator_disagreement": index == 0, "outcome_label_reserved": False}


def fixture(root):
    rows = [row("transfer", p, i, y) for p in POSITIONS for i in range(ATHLETES) for y in range(2021, 2025)]
    # Same-school rows share athlete IDs with transfers, so the purge is exercised.
    rows += [row("same_school", p, i, y) for p in POSITIONS for i in range(ATHLETES + 4) for y in range(2019, 2024)]
    with (root / "flat.jsonl").open("w") as stream:
        for value in rows:
            stream.write(json.dumps(value) + "\n")
    ids = lambda cohort, low, high: [r["example_id"] for r in rows if r["cohort"] == cohort and low <= r["outcome_year"] <= high]
    scales = {v: {p: {"count_per_game": 1.0, "yards_per_game": 5.0} for p in POSITIONS}
              for v in ("all_accepted", "excluding_numerator_disagreement")}
    manifest = {"dataset_version": "regular-season-rates-v1", "schema": {"games_max": 14},
                "config": {"scale_min_training_rate_pairs": 2},
                "outputs": {"flat.jsonl": {"sha256": digest(root / "flat.jsonl")}},
                "folds": {"2023": {"partitions": {"transfer_train": ids("transfer", 2021, 2022),
                                                  "heldout": ids("transfer", 2023, 2023)}},
                          "2024": {"partitions": {"transfer_train": ids("transfer", 2021, 2023),
                                                  "heldout": ids("transfer", 2024, 2024),
                                                  "pretraining": ids("same_school", 2019, 2023),
                                                  "pretraining_duration_train": ids("same_school", 2019, 2022),
                                                  "pretraining_duration_validation": ids("same_school", 2023, 2023)},
                                   "evaluation_rate_scales_ddof0": scales}}}
    (root / "manifest.json").write_text(json.dumps(manifest))
    return manifest, {r["example_id"]: r for r in rows}


def reference_run(root, manifest):
    config = json.loads((ROOT / "config" / "regular_season_rates_dev.json").read_text())
    budget = json.loads((ROOT / "config" / "phase1.json").read_text())["compute_budget"]
    budget.update(max_pretraining_epochs=2, max_transfer_epochs=2)
    (root / "budget.json").write_text(json.dumps({"compute_budget": budget}))
    config.update(budget_contract=str(root / "budget.json"), early_stopping_patience=1)
    position = {p: {t: {"mae": 1.0} for t in ("count_per_game", "yards_per_game")} for p in POSITIONS}
    chosen = lambda index: {"configuration_index": index, "selection_score": 0.7,
                            "by_year": {y: {"by_position": position} for y in ("2023", "2024")}}
    return {"status": "complete", "test_2025_evaluated": False, "flat_sha256": manifest["outputs"]["flat.jsonl"]["sha256"],
            "cumulative_development_hours": 0.1, "config": config,
            "selected": {"gru_h3_player": chosen(0), "gru_h3_destination": chosen(1), "persistence": chosen(0),
                         "gru_pretrained_h3_player": chosen(1), "gru_pretrained_h3_destination": chosen(1)}}


class RateGruRandomSplitTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.config = json.loads((ROOT / "config" / "rate_gru_random_split_80_20_diagnostic.json").read_text())

    def test_partitions_purge_held_out_athletes_everywhere(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest, rows = fixture(Path(directory))
            fold = manifest["folds"]["2024"]
            pool = [rows[k] for k in sorted(set(fold["partitions"]["transfer_train"]) | set(fold["partitions"]["heldout"]))]
            value, purge = split_partitions(pool, fold, rows, self.config, 0, 2)
            part = value["part"]
            held = {r["player_id"] for r in part["heldout"]}
            inner_held = held | {r["player_id"] for r in part["internal_transfer_validation"]}
            for name, members in part.items():
                athletes = {r["player_id"] for r in members}
                if name == "heldout":
                    continue
                self.assertFalse(athletes & held, name)
                if name.startswith("internal_") and name != "internal_transfer_validation":
                    self.assertFalse(athletes & inner_held, name)
            self.assertLess(purge["pretraining"]["outer_rows"], purge["pretraining"]["source_rows"])
            self.assertLess(purge["pretraining"]["internal_rows"], purge["pretraining"]["outer_rows"])
            self.assertEqual(split_partitions(pool, fold, rows, self.config, 0, 2)[0]["part"]["heldout"], part["heldout"])

    def test_end_to_end_reloads_checkpoints_and_chains_compute(self):
        with tempfile.TemporaryDirectory() as directory, threadpool_limits(limits=1):
            root = Path(directory)
            manifest, _ = fixture(root)
            reference = reference_run(root, manifest)
            (root / "r3.json").write_text(json.dumps(reference))
            (root / "prior.json").write_text(json.dumps({"cumulative_development_hours": 0.2}))
            config = {**self.config, "split_seeds": [0], "pilot_epochs": 1}
            (root / "config.json").write_text(json.dumps(config))
            args = Namespace(config=root / "config.json", dataset_dir=root, reference_run=root / "r3.json",
                             prior_run=root / "prior.json", output_dir=root / "out")
            report = run(args)
            self.assertEqual(report["status"], "complete")
            self.assertFalse(report["test_2025_evaluated"])
            self.assertGreater(report["cumulative_development_hours"], 0.2)
            self.assertEqual(len(report["fits"]), 1 + 4 * 3)
            self.assertEqual(len(report["pretraining"]), 2 * 3)
            self.assertAlmostEqual(report["temporal_reference"]["gru_h3_player"]["common_scales"], 0.6)
            self.assertTrue(all(p["corpus"]["heldout_overlap_athletes"] == 0 for p in report["pretraining"]))
            self.assertEqual(report["partitions"]["0"]["athlete_overlap"]["shared_athletes"], 0)
            records = [json.loads(line) for line in (args.output_dir / "predictions.jsonl").read_text().splitlines()]
            self.assertEqual({r["split_seed"] for r in records}, {0})
            self.assertNotIn("year", records[0])
            rows = {r["example_id"]: r for r in map(json.loads, (root / "flat.jsonl").read_text().splitlines())}
            fold = manifest["folds"]["2024"]
            pool = [rows[k] for k in sorted(set(fold["partitions"]["transfer_train"]) | set(fold["partitions"]["heldout"]))]
            part = split_partitions(pool, fold, rows, config, 0, 2)[0]["part"]
            for fit in report["fits"]:
                if fit["variant"] == "persistence":
                    continue
                saved = torch.load(fit["checkpoint"], weights_only=True)
                self.assertEqual(digest(fit["checkpoint"]), fit["checkpoint_sha256"])
                pre = RatePreprocessor().fit(part["pretraining"], part["transfer_train"], 3, fit["context"])
                transform = TargetTransform().fit(part["pretraining"], "rates", 14)
                self.assertEqual(pre.metadata(), saved["preprocessing"])
                features = pre.features(part["heldout"])
                model = build_network(fit["settings"], features, "gru")
                model.load_state_dict(saved["state_dict"])
                rates, _ = predict_rates(model, pre, transform, part["heldout"])
                stored = [r["rates"] for r in records if r["variant"] == fit["variant"] and r["seed"] == fit["seed"]]
                np.testing.assert_allclose(rates, stored)
            with self.assertRaises(FileExistsError):
                run(args)

    def test_rejects_unselected_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, _ = fixture(root)
            reference = reference_run(root, manifest)
            reference["selected"]["gru_h3_player"]["configuration_index"] = 2
            (root / "r3.json").write_text(json.dumps(reference))
            config = {**copy.deepcopy(self.config), "pilot_epochs": 1}
            (root / "config.json").write_text(json.dumps(config))
            args = Namespace(config=root / "config.json", dataset_dir=root, reference_run=root / "r3.json",
                             prior_run=root / "r3.json", output_dir=root / "out")
            with self.assertRaisesRegex(ValueError, "selected R3 configuration"):
                run(args)


if __name__ == "__main__":
    unittest.main()
