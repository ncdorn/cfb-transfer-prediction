import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audit_same_school import audit_year, breakdown, roster_ids


class SameSchoolAuditTests(unittest.TestCase):
    def setUp(self):
        self.player = {"id": "7", "team": "School", "firstName": "Test", "lastName": "Player",
                       "position": "QB"}
        self.rosters = {year: {"7": [dict(self.player)]} for year in range(2018, 2022)}
        self.teams = {year: {"School"} for year in range(2018, 2022)}
        self.stats = {year: {} for year in range(2018, 2022)}

    def run_audit(self, portals=None):
        return audit_year(2021, self.rosters, self.teams, self.stats, portals or {})

    def test_missing_targets_are_unknown_and_history_stops_before_outcome(self):
        self.stats[2021][("7", "School", "passing")] = {"ATT": "0"}
        rows, excluded = self.run_audit()
        self.assertEqual(excluded, [])
        self.assertEqual(rows[0]["target_count"], "0")
        self.assertIsNone(rows[0]["target_yards"])
        self.assertEqual(rows[0]["observed_history_seasons"], 0)
        self.assertEqual([h["year"] for h in rows[0]["history"]], [2018, 2019, 2020])
        self.assertEqual(breakdown(rows)["explicit_zero_count"], 1)
        self.stats[2021] = {}
        self.assertEqual(breakdown(self.run_audit()[0])["both_targets_unknown"], 1)

    def test_portal_conflict_excludes_even_when_rosters_show_continuity(self):
        portals = {2021: [{"firstName": "Test", "lastName": "Player", "origin": "School",
                           "destination": "Other"}]}
        rows, excluded = self.run_audit(portals)
        self.assertEqual(rows, [])
        self.assertEqual(excluded[0]["reason"], "conflicting_outcome_portal_record")

    def test_multi_school_stats_and_ambiguous_ids_excluded(self):
        self.stats[2021][("7", "Other", "passing")] = {"ATT": "4"}
        self.assertEqual(self.run_audit()[1][0]["reason"], "outcome_stats_at_other_school")
        self.rosters[2021]["7"].append({**self.player, "team": "Other"})
        self.assertEqual(self.run_audit()[1][0]["reason"], "ambiguous_outcome_roster_id")

    def test_position_comes_from_prior_season_and_history_can_cross_schools(self):
        self.rosters[2021]["7"][0]["position"] = "WR"
        self.rosters[2019]["7"][0]["team"] = "Earlier"
        self.stats[2019][("7", "Earlier", "passing")] = {"ATT": "3"}
        rows, _ = self.run_audit()
        self.assertEqual(rows[0]["position"], "QB")
        self.assertTrue(rows[0]["position_changed"])
        self.assertEqual(rows[0]["observed_history_seasons"], 1)

    def test_duplicate_roster_rows_collapse_but_conflicts_remain(self):
        roster, duplicate_count = roster_ids([self.player, dict(self.player),
                                            {**self.player, "team": "Other"}])
        self.assertEqual(duplicate_count, 1)
        self.assertEqual(len(roster["7"]), 2)


if __name__ == "__main__":
    unittest.main()
