import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from regular_season_participation import build, digest, inventory_rows, schedule_candidates, write_json, write_jsonl


def example(cohort="transfer", year=2024, player_id="123", school="Kansas State"):
    return {"example_id": f"{cohort}:{year}:{player_id}:{school}", "cohort": cohort,
            "player_id": player_id, "player_name": "Test Player", "school": school,
            "outcome_year": year, "position": "QB", "cutoff": f"{year}-08-01T00:00:00Z",
            "targets": [0.0, 0.0], "target_mask": [True, True],
            "label_status": "verified_zero_from_game_boxes", "label_sources": [], "cohort_sources": [],
            "history": [{"year": y, "school": school, "values": [None, None], "observed_mask": [False, False],
                         "sources": [], "unavailable_reason": None, "roster_verified": True}
                        for y in range(year - 3, year)]}


class ParticipationInventoryTests(unittest.TestCase):
    def test_shared_requests_keep_nonproducers_and_mask_gp(self):
        transfer, same_school = example(), example("same_school")
        records, unresolved = inventory_rows([transfer, same_school])
        self.assertEqual(len(records), 4)
        self.assertEqual(unresolved, [])
        for record in records:
            self.assertEqual(len(record["uses"]), 2)
            self.assertIsNone(record["games_played"])
            self.assertFalse(record["games_observed"])
            self.assertIsNone(record["accepted_game_ids"])
        outcome = records[-1]["uses"][0]
        self.assertEqual(outcome["values"], [0.0, 0.0])
        self.assertEqual(outcome["zero_production_verified"], [True, True])

    def test_unresolved_history_is_retained_without_inventing_school_or_zero(self):
        row = example()
        row["history"][0].update(school=None, roster_verified=False, unavailable_reason="missing_roster")
        records, unresolved = inventory_rows([row])
        self.assertEqual(len(records), 3)
        self.assertEqual(len(unresolved), 1)
        self.assertIsNone(unresolved[0]["school"])
        self.assertEqual(unresolved[0]["observed_mask"], [False, False])
        row["history"][0].update(values=[1.0, None], observed_mask=[True, False])
        with self.assertRaisesRegex(ValueError, "Unresolved historical school"):
            inventory_rows([row])

    def test_history_cutoff_duplicate_and_identity_checks(self):
        row = example()
        with self.assertRaisesRegex(ValueError, "Duplicate source"):
            inventory_rows([row, row])
        other = example("same_school")
        other["player_name"] = "Different Person"
        with self.assertRaisesRegex(ValueError, "identity collision"):
            inventory_rows([row, other])
        future = copy.deepcopy(row)
        future["history"][0]["year"] = 2024
        with self.assertRaisesRegex(ValueError, "pre-cutoff"):
            inventory_rows([future])
        row["cutoff"] = "2024-09-01T00:00:00Z"
        with self.assertRaisesRegex(ValueError, "cutoff"):
            inventory_rows([row])
        with self.assertRaisesRegex(ValueError, "cohort/year"):
            inventory_rows([example(year=2025)])

    def test_invalid_production_masks_and_nonfinite_values_fail(self):
        for values, masks in (([None, 4], [True, True]), ([0, float("nan")], [True, True]),
                              ([True, 0], [True, True]), ([-1, 0], [True, True]), ([1.5, 0], [True, True])):
            row = example()
            row.update(targets=values, target_mask=masks)
            with self.assertRaisesRegex(ValueError, "production"):
                inventory_rows([row])

    def fixture(self, root):
        dataset, raw = root / "dataset", root / "raw"
        dataset.mkdir()
        raw.mkdir()
        source = raw / "production.json"
        write_json(source, {"url": "https://api.collegefootballdata.com/stats/player/season?year=2024",
                            "retrieved_at": "2026-11-10T10:00:00+00:00", "records": []})
        rows = [example(), example("same_school", 2014), example(year=2025)]
        for row in rows:
            row.update(label_sources=[str(source)], cohort_sources=[str(source)])
            for h in row["history"]:
                h["sources"] = [str(source)]
        write_jsonl(dataset / "source.jsonl", rows)
        write_jsonl(dataset / "review.jsonl", [
            {"cohort": "same_school", "outcome_year": 2014, "reasons": ["unknown_target_pair"]},
            {"cohort": "transfer", "outcome_year": 2025, "reasons": ["reserved_test"]}])
        write_json(dataset / "manifest.json", {"dataset_version": "retrospective-v1",
                   "outputs": {name: {"sha256": digest(dataset / name)} for name in ("source.jsonl", "review.jsonl")},
                   "sources": [{"path": str(source), "sha256": digest(source)}]})
        review = root / "review.json"
        write_json(review, {"conflicts": [{"player_id": "123", "season": 2021, "reported_games": 5,
                                          "verified_games": 6, "resolution": "mask_games_and_rates"}]})
        return dataset, raw, review

    def test_offline_build_historical_gaps_exclusions_hashes_and_no_test_requests(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset, raw, review = self.fixture(root)
            report = build(dataset, raw, [], review, root / "out")
            self.assertEqual(report["examples"], {"same_school": 1, "transfer": 1})
            self.assertEqual(report["source_seasons"], [2011, 2012, 2013, 2014, 2021, 2022, 2023, 2024])
            self.assertEqual(report["request_estimate"]["additional_cfbd_schedule_requests"], 16)
            self.assertEqual(report["original_exclusions"][0]["reason"], "unknown_target_pair")
            self.assertEqual(len(report["original_exclusions"]), 1)
            self.assertFalse(any(report["gates"].values()))
            self.assertEqual(report["verified_gp_rows"], 0)
            self.assertEqual(report["new_api_requests"], 0)
            for name, metadata in report["outputs"].items():
                self.assertEqual(digest(root / "out" / name), metadata["sha256"])
            second = build(dataset, raw, [], review, root / "repeat")
            self.assertEqual(report, second)
            with self.assertRaises(FileExistsError):
                build(dataset, raw, [], review, root / "out")
            (dataset / "source.jsonl").write_text("changed")
            with self.assertRaisesRegex(ValueError, "table hash mismatch"):
                build(dataset, raw, [], review, root / "bad")
            self.assertFalse((root / "bad").exists())

    def test_secondary_full_season_gp_and_known_conflicts_never_become_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset, raw, review = self.fixture(root)
            path = raw / "2021_123.json"
            write_json(path, {"url": "https://sports.core.api.espn.com/v2/sports/football/leagues/college-football/seasons/2021/types/3/athletes/123/statistics/0",
                              "retrieved_at": "2026-11-10T10:00:00+00:00", "http_status": 200,
                              "record": {"splits": {"categories": [{"name": "general", "stats": [{"name": "gamesPlayed", "value": 5}]}]}}})
            write_json(raw / "stats_2021_123.json", json.loads(path.read_text()))
            write_json(raw / "athlete_2021_123.json", {
                "url": "https://sports.core.api.espn.com/v2/sports/football/leagues/college-football/seasons/2021/athletes/123",
                "retrieved_at": "2026-11-10T10:00:00+00:00", "http_status": 200,
                "record": {"id": "123", "fullName": "Test Player", "team": None}})
            report = build(dataset, raw, [raw], review, root / "out")
            records = [json.loads(line) for line in (root / "out/participation_inventory.jsonl").read_text().splitlines()]
            row = next(r for r in records if r["season"] == 2021)
            self.assertEqual(row["reported_gp_claims"][0]["reported_games"], 5)
            self.assertEqual(len(row["reported_gp_claims"]), 2)
            self.assertEqual(row["candidate_identity_sources"][0]["original_name"], "Test Player")
            self.assertFalse(row["candidate_identity_sources"][0]["accepted_crosswalk"])
            self.assertIsNone(row["candidate_identity_sources"][0]["team_ref"])
            self.assertFalse(row["reported_gp_claims"][0]["accepted"])
            self.assertIsNone(row["games_played"])
            self.assertEqual(report["known_conflicts"]["records"][0]["regular_season_resolution"],
                             "unknown_pending_identity_and_horizon_review")

    def test_raw_source_changes_fail_before_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset, raw, review = self.fixture(root)
            (raw / "production.json").write_text("changed")
            with self.assertRaisesRegex(ValueError, "Source hash mismatch"):
                build(dataset, raw, [], review, root / "out")
            self.assertFalse((root / "out").exists())

    def test_multi_school_seasons_are_separate_requests_for_both_schools(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset, raw, review = self.fixture(root)
            rows = [json.loads(line) for line in (dataset / "source.jsonl").read_text().splitlines()]
            rows.append(example("same_school", school="Other School"))
            write_jsonl(dataset / "source.jsonl", rows)
            manifest = json.loads((dataset / "manifest.json").read_text())
            manifest["outputs"]["source.jsonl"]["sha256"] = digest(dataset / "source.jsonl")
            write_json(dataset / "manifest.json", manifest)
            build(dataset, raw, [], review, root / "out")
            records = [json.loads(line) for line in (root / "out/participation_inventory.jsonl").read_text().splitlines()]
            season = [r for r in records if r["season"] == 2024]
            self.assertEqual({r["school"] for r in season}, {"Kansas State", "Other School"})
            self.assertTrue(all(r["multi_school_season"] for r in season))

    def test_candidate_games_keep_fcs_and_incomplete_games_without_acceptance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset, raw, review = self.fixture(root)
            path = raw / "games_2024_seasonType_regular_classification_fbs.json"
            games = [{"id": i, "season": 2024, "seasonType": "regular", "completed": i != 14,
                      "startDate": "2024-11-01T00:00:00Z", "homeTeam": "Kansas State", "awayTeam": "FCS School",
                      "homeClassification": "fbs", "awayClassification": "fcs"} for i in range(1, 15)]
            snapshot = {"url": "https://api.collegefootballdata.com/games?year=2024&seasonType=regular&classification=fbs",
                        "retrieved_at": "2026-11-10T10:00:00+00:00", "records": games}
            write_json(path, snapshot)
            report = build(dataset, raw, [], review, root / "out")
            schools = [json.loads(line) for line in (root / "out/school_seasons.jsonl").read_text().splitlines()]
            school = next(r for r in schools if r["season"] == 2024)
            self.assertEqual(len(school["candidate_games"]), 14)
            self.assertEqual(len(school["provider_completed_regular_game_ids"]), 13)
            self.assertIsNone(school["accepted_game_ids"])
            self.assertEqual(report["request_estimate"]["additional_cfbd_schedule_requests"], 15)
            snapshot["records"].append(games[0])
            write_json(path, snapshot)
            with self.assertRaisesRegex(ValueError, "Duplicate game ID"):
                schedule_candidates({2024}, raw, {})
            snapshot["records"] = [games[0]]
            write_json(path, snapshot)
            postseason = copy.deepcopy(snapshot)
            postseason["url"] = postseason["url"].replace("seasonType=regular", "seasonType=postseason")
            postseason["records"][0]["seasonType"] = "postseason"
            write_json(raw / "games_2024_seasonType_postseason_classification_fbs.json", postseason)
            with self.assertRaisesRegex(ValueError, "Duplicate game ID"):
                schedule_candidates({2024}, raw, {})


if __name__ == "__main__":
    unittest.main()
