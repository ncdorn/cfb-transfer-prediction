import copy
import json
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from build_phase1_dataset import make_folds
from phase2_models import POSITIONS, digest, load_dataset
from run_phase5 import (grouped_interval, human_benchmark, purged_fold, run, selected_suite, verify)
from test_phase2 import example
import test_phase4_finetuning
from audit_phase5_humans import ProjectionPage, audit as audit_humans


def folds_for_flat_rows(rows, years):
    source = []
    for row in rows:
        record = {**row, "history": [{"observed_mask": row["history_mask"][i:i + 2]} for i in range(0, 6, 2)],
                  "any_stat_history_depth": 3, "label_status": "observed_season"}
        source.append(record)
    return make_folds(source, years)


class Phase5Tests(unittest.TestCase):
    def rows(self):
        rows = [example(p, year, index, cohort) for cohort, years in
                (("transfer", range(2021, 2025)), ("same_school", range(2019, 2024)))
                for year in years for p in POSITIONS for index in range(5)]
        for row in rows:
            if not row["player_id"].endswith(":0"):
                row["player_id"] += f":{row['outcome_year']}"
        return {r["example_id"]: r for r in rows}

    def test_purge_removes_outer_and_inner_athletes_and_refits_scales(self):
        rows = self.rows()
        original = folds_for_flat_rows(list(rows.values()), [2023])["2023"]
        fold = purged_fold(rows, original, 2023)
        outer = {rows[k]["player_id"] for k in fold["partitions"]["heldout"]}
        inner = {rows[k]["player_id"] for k in fold["partitions"]["internal_transfer_validation"]}
        for name, keys in fold["partitions"].items():
            if name != "heldout":
                self.assertFalse(outer & {rows[k]["player_id"] for k in keys})
            if name.startswith("internal_") and name != "internal_transfer_validation":
                self.assertFalse(inner & {rows[k]["player_id"] for k in keys})
        self.assertNotEqual(fold["evaluation_yards_scales_ddof0"], original["evaluation_yards_scales_ddof0"])
        changed = copy.deepcopy(rows)
        for key in fold["partitions"]["heldout"]:
            changed[key]["targets"] = [1e9, 1e9]
        self.assertEqual(purged_fold(changed, original, 2023)["evaluation_yards_scales_ddof0"], fold["evaluation_yards_scales_ddof0"])
        bad = copy.deepcopy(original)
        bad["athlete_purged_partitions"]["pretraining"].append(original["partitions"]["heldout"][0])
        with self.assertRaisesRegex(ValueError, "held-out athlete"):
            purged_fold(rows, bad, 2023)

    def test_bootstrap_preserves_position_year_weights_and_pairing(self):
        rows = self.rows()
        folds = {year: {"rows": [r for r in rows.values() if r["cohort"] == "transfer" and r["outcome_year"] == year]}
                 for year in (2023, 2024)}
        reference = {year: np.ones(len(fold["rows"])) for year, fold in folds.items()}
        model = {year: values - 0.2 for year, values in reference.items()}
        for grouping in ("athlete", "destination"):
            report = grouped_interval(folds, reference, model, 100, grouping)
            self.assertAlmostEqual(report["difference"], -0.2)
            np.testing.assert_allclose(report["interval_95_percentile"], [-0.2, -0.2])
            self.assertEqual(report, grouped_interval(folds, reference, model, 100, grouping))
        missing = {2023: {"rows": folds[2023]["rows"][5:]}}
        with self.assertRaisesRegex(ValueError, "all positions"):
            grouped_interval(missing, {2023: reference[2023][5:]}, {2023: model[2023][5:]}, 10, "athlete")

    def test_selection_ties_keep_declared_order(self):
        candidates = {"first": {"canonical_variant": "gru_scratch_h3_player", "selection_score": 0.6},
                      "second": {"canonical_variant": "gru_scratch_h3_player", "selection_score": 0.6}}
        self.assertEqual(selected_suite(candidates), {"gru_scratch_h3_player": "first"})
        candidates["second"]["selection_score"] = 0.59
        self.assertEqual(selected_suite(candidates), {"gru_scratch_h3_player": "second"})

    def test_human_archive_parser_preserves_headers_and_destination_evidence(self):
        page = ProjectionPage()
        page.feed('<h4>Will <span>Howard</span>, Ohio State</h4><table><tr><th>Player</th><th>Passing Yards</th></tr>'
                  '<tr><td>Will Howard</td><td>2,800</td></tr></table>Average: 12 games')
        self.assertEqual(page.headings, ["Will Howard, Ohio State"])
        self.assertEqual(page.tables, [[["Player", "Passing Yards"], ["Will Howard", "2,800"]]])

    def test_human_audit_rejects_inferred_horizons_and_unmatched_names(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = example("QB", 2024, 0)
            row.update(player_name="Will Howard", school="Ohio State")
            for name in ("flat.jsonl", "source.jsonl"):
                (root / name).write_text(json.dumps(row) + "\n")
            manifest = {"dataset_version": "retrospective-v1", "outputs": {
                name: {"sha256": digest(root / name)} for name in ("flat.jsonl", "source.jsonl")}}
            (root / "manifest.json").write_text(json.dumps(manifest))
            snapshot = root / "archived.html"
            html = ('<h4>Will Howard, Ohio State</h4><table><tr><th>Player</th><th>Passing Yards</th></tr>'
                    '<tr><td>Will Howard</td><td>2,800</td></tr><tr><td>Unknown Player</td><td>3,000</td></tr></table>')
            snapshot.write_text(html + 'Average: 12 games')
            evidence = {"sources": [{"id": "qb", "outcome_year": 2024, "archived_version": {
                "path": str(snapshot), "sha256": digest(snapshot), "capture_timestamp": "20240701000000"}}]}
            (root / "audit.json").write_text(json.dumps(evidence))
            result = audit_humans(root, root)
            self.assertEqual(result["verified_projections"], 1)
            self.assertEqual(result["projections"][0]["prediction"], [None, 2800.0])
            self.assertEqual(len(result["exclusions"]), 1)
            snapshot.write_text(html)
            evidence["sources"][0]["archived_version"]["sha256"] = digest(snapshot)
            (root / "audit.json").write_text(json.dumps(evidence))
            self.assertEqual(audit_humans(root, root)["verified_projections"], 0)

    def test_human_forecasts_require_pre_cutoff_verified_versions(self):
        rows = self.rows()
        manifest = {"folds": folds_for_flat_rows(list(rows.values()), [2023, 2024])}
        with tempfile.TemporaryDirectory() as directory:
            snapshot = Path(directory) / "snapshot.html"
            snapshot.write_text("Archived horizon and projection evidence")
            row = next(r for r in rows.values() if r["outcome_year"] == 2024 and r["cohort"] == "transfer")
            audit = {"verified_projections": 1, "sources": [{"id": "source", "eligible": True,
                     "archived_version": {"path": str(snapshot), "sha256": digest(snapshot), "capture_timestamp": "20240701000000"}}],
                     "projections": [{"example_id": row["example_id"], "outcome_year": 2024, "position": row["position"],
                     "source_id": "source", "snapshot_sha256": digest(snapshot), "target_mask": [False, True], "prediction": [None, 100.0]}]}
            arrays = {name: {2024: np.zeros((3, len(manifest["folds"]["2024"]["partitions"]["heldout"]), 2))}
                      for name in ("gru", "persistence")}
            suite = {"gru_scratch_h3_player": "gru", "persistence": "persistence"}
            report = human_benchmark(audit, manifest, rows, suite, arrays, 10)
            self.assertIsNone(report["primary_score"])
            self.assertEqual(report["coverage"]["2024"]["QB"]["verified_covered"], {"count": 0, "yards": 1})
            self.assertIsNone(report["covered_target_metrics"]["2024/QB/yards"]["paired"]["gru_minus_human"]["athlete_interval_95"])
            audit["sources"][0]["archived_version"]["capture_timestamp"] = "20240801000000"
            with self.assertRaisesRegex(ValueError, "Unverified human"):
                human_benchmark(audit, manifest, rows, suite, arrays, 10)

    def test_end_to_end_freezes_and_verifies_purged_matrix(self):
        with tempfile.TemporaryDirectory() as directory, threadpool_limits(limits=1):
            root = Path(directory)
            helper = test_phase4_finetuning.FineTuningTests()
            helper.setUp()
            original_fixture = helper.fixture.prepare_fixture

            def fixture(path):
                manifest, _ = original_fixture(path)
                _, indexed = load_dataset(path)
                for row in indexed.values():
                    if not row["player_id"].endswith(":0"):
                        row["player_id"] += f":{row['outcome_year']}"
                rows = list(indexed.values())
                (path / "flat.jsonl").write_text("\n".join(json.dumps(r) for r in rows + [{"outcome_year": 2025}]) + "\n")
                manifest["outputs"]["flat.jsonl"]["sha256"] = digest(path / "flat.jsonl")
                manifest["folds"] = folds_for_flat_rows(rows, [2023, 2024])
                (path / "manifest.json").write_text(json.dumps(manifest))
                return manifest, indexed

            helper.fixture.prepare_fixture = fixture
            source_args = helper.prepare_runs(root)
            repo = Path(__file__).resolve().parents[1]
            config = json.loads((repo / "config/phase5.json").read_text())
            audit_path = root / "human_audit.json"
            audit_path.write_text(json.dumps({"sources": [{"id": "unavailable", "eligible": False}], "verified_projections": 0}))
            config.update(source_runs=[str(source_args.baseline_dir), str(source_args.sequence_dir), str(source_args.pretraining_dir)],
                          prior_run=str(source_args.prior_run), pretraining_run=str(source_args.pretraining_dir / "run.json"),
                          human_audit=str(audit_path), bootstrap_repetitions=20, pilot_epochs=1)
            config_path = root / "phase5.json"
            config_path.write_text(json.dumps(config))
            args = Namespace(config=config_path, dataset_dir=root, output_dir=root / "phase5")
            result = run(args)
            self.assertEqual(len(result["sensitivity"]["fits"]), 48)
            verified = verify(args.output_dir, root)
            self.assertEqual(verified["verified_transfer_checkpoints"], 48)
            self.assertFalse(result["test_2025_evaluated"])
            self.assertGreater(result["cumulative_development_hours"], result["prior_development_hours"])
            frozen_path = args.output_dir / "frozen_contract.json"
            frozen = json.loads(frozen_path.read_text())
            self.assertTrue(all(1 <= value <= 2 for record in frozen["models"].values() for value in record["transfer_epochs_by_seed"].values()))
            with self.assertRaises(FileExistsError):
                run(args)
            frozen["champion"] = "persistence"
            frozen_path.write_text(json.dumps(frozen))
            with self.assertRaisesRegex(ValueError, "Frozen model"):
                verify(args.output_dir, root)
            frozen["champion"] = json.loads((args.output_dir / "declared_contract.json").read_text())["champion"]
            frozen_path.write_text(json.dumps(frozen))
            Path(result["sensitivity"]["fits"][0]["checkpoint"]).write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "Checkpoint hash"):
                verify(args.output_dir, root)
            prior = json.loads(Path(config["prior_run"]).read_text())
            prior["cumulative_development_hours"] = 12
            exhausted = root / "exhausted.json"
            exhausted.write_text(json.dumps(prior))
            config["prior_run"] = str(exhausted)
            config_path.write_text(json.dumps(config))
            args.output_dir = root / "blocked"
            with self.assertRaisesRegex(RuntimeError, "No development compute"):
                run(args)


if __name__ == "__main__":
    unittest.main()
