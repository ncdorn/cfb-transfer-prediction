import argparse
import contextlib
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from build_phase1_dataset import (Snapshots, build, compute_estimate, destination_context,
                                  feature_views, history_for, make_folds, number)
from finalize_phase0_audit import POSITIONS
from phase0_audit import BASE_URL
from urllib.parse import urlencode


class Phase1DatasetTests(unittest.TestCase):
    def setUp(self):
        player = {"id": "7", "firstName": "Test", "lastName": "Player", "team": "School", "position": "QB"}
        self.rosters = {y: {"7": [dict(player)]} for y in range(2018, 2022)}
        self.stats = {y: {} for y in range(2018, 2022)}
        self.names = {y: {} for y in range(2018, 2022)}
        self.paths = {(y, c): f"{y}-{c}.json" for y in range(2018, 2022) for c in ("roster", "passing")}

    def history(self):
        return history_for("7", "Test Player", "QB", 2021, self.rosters,
                           self.stats, self.names, self.paths)

    def test_future_data_is_excluded_and_missing_is_distinct_from_zero(self):
        self.stats[2018][("7", "School", "passing")] = {"ATT": "0", "YDS": "0"}
        self.stats[2021][("7", "School", "passing")] = {"ATT": "999", "YDS": "9999"}
        self.rosters[2019] = {}
        history = self.history()
        self.assertEqual([h["year"] for h in history], [2018, 2019, 2020])
        self.assertEqual(history[0]["values"], [0, 0])
        self.assertEqual(history[0]["observed_mask"], [True, True])
        self.assertEqual(history[1]["values"], [None, None])
        self.assertFalse(history[1]["padding"])
        self.assertEqual(history[1]["unavailable_reason"], "missing_roster")
        self.assertEqual(history[2]["observed_mask"], [False, False])

    def test_ambiguous_ids_and_unverified_aliases_mask_history(self):
        self.stats[2018][("7", "School", "passing")] = {"ATT": "12", "YDS": "100"}
        self.rosters[2018]["7"].append({**self.rosters[2018]["7"][0], "team": "Other"})
        self.stats[2019][("7", "School", "passing")] = {"ATT": "5"}
        self.names[2019][("7", "School")] = {"Unverified Alias"}
        history = self.history()
        self.assertEqual(history[0]["unavailable_reason"], "ambiguous_roster_id")
        self.assertEqual(history[1]["unavailable_reason"], "stat_name_disagreement")
        self.assertEqual(history[0]["values"], [None, None])
        self.assertEqual(history[1]["values"], [None, None])

    def test_history_can_follow_a_player_across_schools(self):
        self.rosters[2018]["7"][0]["team"] = "Earlier School"
        self.stats[2018][("7", "Earlier School", "passing")] = {"ATT": "2", "YDS": "14"}
        self.assertEqual(self.history()[0]["values"], [2, 14])

    def test_views_match_without_identity_or_label_evidence_in_features(self):
        history = self.history()
        row = {"example_id": "example", "cohort": "transfer", "player_id": "7", "outcome_year": 2021,
               "position": "QB", "targets": [2, 14], "target_mask": [True, True],
               "history": history, "destination_values": [None] * 6,
               "outcome_roster_position": "SECRET", "label_sources": ["outcome-evidence"]}
        flat, sequence = feature_views(row)
        self.assertEqual(flat["history"], [v for pair in sequence["history"] for v in pair])
        self.assertEqual(flat["history_mask"], [m for pair in sequence["history_mask"] for m in pair])
        self.assertEqual(flat["season_offsets"], [-3, -2, -1])
        self.assertNotIn("outcome_roster_position", flat)
        self.assertNotIn("label_sources", sequence)

    def test_context_requires_observed_attempts_and_never_manufactures_a_fraction(self):
        fields = {"netPassingYards": 200, "passAttempts": 10, "rushingYards": -3, "rushingAttempts": 30}
        self.assertEqual(destination_context(fields), [200, 10, -3, 30, 40, 0.25])
        self.assertEqual(destination_context({})[-2:], [None, None])
        self.assertEqual(destination_context({"passAttempts": 0, "rushingAttempts": 0})[-2:], [0, None])

    def test_nonfinite_and_invalid_counts_fail(self):
        for value in ("NaN", "Infinity", "1e999"):
            with self.assertRaises(ValueError):
                number(value)
        for value in (-1, 1.5):
            with self.assertRaises(ValueError):
                number(value, count=True)
        self.assertEqual(number(-2), -2)

    def fold_rows(self):
        rows = []
        for cohort, years in (("transfer", range(2021, 2026)), ("same_school", range(2019, 2025))):
            for year in years:
                for position in ("QB", "RB", "WR", "TE"):
                    for index in range(2):
                        rows.append({"example_id": f"{cohort}:{year}:{position}:{index}", "cohort": cohort,
                                     "player_id": f"{position}:{index}", "outcome_year": year, "position": position,
                                     "targets": [1, year - 2020 + index], "target_mask": [True, True],
                                     "history": self.history(), "any_stat_history_depth": 0,
                                     "label_status": "observed_season"})
        return rows

    def test_folds_obey_internal_and_outer_boundaries_and_purge_both_corpora(self):
        rows = self.fold_rows()
        indexed = {r["example_id"]: r for r in rows}
        folds = make_folds(rows, [2023, 2024, 2025])
        fold = folds["2023"]
        self.assertEqual(fold["evaluation_yards_scales_ddof0"]["QB"], math.sqrt(0.5))
        self.assertEqual(fold["internal_evaluation_yards_scales_ddof0"]["QB"], 0.5)
        self.assertTrue(all(indexed[k]["outcome_year"] < 2022 for k in fold["partitions"]["internal_pretraining"]))
        self.assertTrue(all(indexed[k]["outcome_year"] < 2023 for k in fold["partitions"]["pretraining"]))
        self.assertTrue(all(not keys for keys in fold["athlete_purged_partitions"].values()))
        for row in rows:
            if row["outcome_year"] == 2025:
                row["targets"][1] = 1e9
        self.assertEqual(make_folds(rows, [2023])["2023"]["evaluation_yards_scales_ddof0"],
                         fold["evaluation_yards_scales_ddof0"])

    def test_zero_evaluation_scale_fails_instead_of_adding_epsilon(self):
        rows = self.fold_rows()
        for row in rows:
            row["targets"][1] = 0
        with self.assertRaisesRegex(ValueError, "Invalid evaluation scale"):
            make_folds(rows, [2023])

    def test_snapshot_validation_is_offline_and_rejects_wrong_urls(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            loader = Snapshots(root)
            with self.assertRaises(FileNotFoundError):
                loader.load("/roster", 2020)
            file = root / "roster_2020.json"
            file.write_text(json.dumps({"url": "wrong", "retrieved_at": "2026-10-20T00:00:00Z", "records": [{}]}))
            with self.assertRaisesRegex(ValueError, "Invalid or empty"):
                loader.load("/roster", 2020)
            stat_file = root / "stats_player_season_2020_seasonType_regular_category_passing.json"
            stat_file.write_text(json.dumps({
                "url": BASE_URL + "/stats/player/season?year=2020&seasonType=regular&category=passing",
                "retrieved_at": "2026-10-20T00:00:00Z", "records": [{"category": "passing"}]}))
            with self.assertRaises(KeyError):
                loader.load("/stats/player/season", 2020, {"seasonType": "regular", "category": "passing"})

    def test_complete_offline_build_excludes_ambiguous_outcomes_and_preserves_views(self):
        config = Path(__file__).resolve().parents[1] / "config/phase1.json"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "raw"
            raw.mkdir()
            rosters, stats, portals = {}, {}, {}
            for year in range(2011, 2026):
                rosters[year], stats[year], portals[year] = [], [], []
                for position, (category, count) in POSITIONS.items():
                    for index in range(2):
                        aid = f"stay-{position}-{index}"
                        name = f"Stay {position}{index}"
                        rosters[year].append({"id": aid, "firstName": "Stay", "lastName": f"{position}{index}",
                                              "team": "School", "position": position})
                        for field, value in ((count, index + 2), ("YDS", (year - 2010) * 10 + index)):
                            stats[year].append({"season": year, "playerId": aid, "player": name,
                                                "team": "School", "category": category, "statType": field, "stat": str(value)})
            for year in range(2021, 2026):
                for position, (category, count) in POSITIONS.items():
                    for index in range(2):
                        aid = f"transfer-{year}-{position}-{index}"
                        last = f"{year}{position}{index}"
                        for season in range(year - 3, year + 1):
                            school = "Destination" if season == year else "School"
                            rosters[season].append({"id": aid, "firstName": "Transfer", "lastName": last,
                                                    "team": school, "position": position})
                            for field, value in ((count, index + 2), ("YDS", (year - 2020) * 10 + index)):
                                stats[season].append({"season": season, "playerId": aid,
                                                      "player": "Unverified Alias" if aid == "transfer-2023-QB-1" and season == year else f"Transfer {last}",
                                                      "team": school, "category": category, "statType": field, "stat": str(value)})
                        portals[year].append({"season": year, "firstName": "Transfer", "lastName": last,
                                              "origin": "School", "destination": "Destination", "position": position,
                                              "transferDate": f"{year}-06-01T00:00:00Z"})
            # A same-ID record at another school is ambiguous even when the name lookup at the destination is unique.
            duplicate = next(p for p in rosters[2024] if p["id"] == "transfer-2024-WR-1")
            rosters[2024].append({**duplicate, "team": "School"})

            def save(path, year, records, params=None):
                params = params or {}
                suffix = "".join(f"_{k}_{v}" for k, v in params.items())
                file = raw / (path.strip("/").replace("/", "_") + f"_{year}{suffix}.json")
                file.write_text(json.dumps({"url": f"{BASE_URL}{path}?{urlencode({'year': year, **params})}",
                                            "retrieved_at": "2026-10-20T00:00:00Z", "records": records}))

            for year in range(2011, 2026):
                save("/roster", year, rosters[year])
                save("/teams/fbs", year, [{"school": s} for s in ("School", "Destination")])
                for category in ("passing", "rushing", "receiving"):
                    save("/stats/player/season", year, [s for s in stats[year] if s["category"] == category],
                         {"seasonType": "regular", "category": category})
                if year >= 2021:
                    save("/player/portal", year, portals[year])
                if 2020 <= year <= 2024:
                    save("/stats/season", year, [{"season": year, "team": "Destination", "statName": f, "statValue": 10}
                                                 for f in ("netPassingYards", "passAttempts", "rushingYards", "rushingAttempts")],
                         {"classification": "fbs"})
            output = root / "processed"
            args = argparse.Namespace(config=config, raw_dir=raw, output_dir=output)
            with contextlib.redirect_stdout(io.StringIO()):
                build(args)
            manifest = json.loads((output / "manifest.json").read_text())
            self.assertEqual(manifest["summary"]["transfer"]["rows"], 38)
            reviews = [json.loads(line) for line in (output / "review.jsonl").read_text().splitlines()]
            self.assertTrue(any(r.get("player_id") == "transfer-2023-QB-1" and
                                "outcome_stat_name_disagreement" in r["reasons"] for r in reviews))
            self.assertTrue(any(r.get("player_id") == "transfer-2024-WR-1" and
                                "ambiguous_roster_id" in r["reasons"] for r in reviews))
            with (output / "flat.jsonl").open() as flat, (output / "sequence.jsonl").open() as sequence:
                for a, b in zip(flat, sequence, strict=True):
                    a, b = json.loads(a), json.loads(b)
                    self.assertEqual(a["example_id"], b["example_id"])
                    self.assertEqual(a["history"], [v for pair in b["history"] for v in pair])
            estimate = compute_estimate(manifest["folds"], manifest["config"])
            self.assertEqual(estimate["required_matrix_development_fit_ceiling"], 288)
            self.assertEqual(manifest["new_api_requests"], 0)
            original_hashes = {k: v["sha256"] for k, v in manifest["outputs"].items()}
            with contextlib.redirect_stdout(io.StringIO()):
                build(args)
            repeated = json.loads((output / "manifest.json").read_text())
            self.assertEqual(original_hashes, {k: v["sha256"] for k, v in repeated["outputs"].items()})


if __name__ == "__main__":
    unittest.main()
