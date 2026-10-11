import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audit_boxscore_presence import (
    boxscore_evidence,
    has_nonzero_value,
    receiving_reconciliation,
    verify_team_receiving,
)


class BoxscorePresenceTests(unittest.TestCase):
    def test_absent_player_stays_unknown_even_when_game_has_receiving_stats(self):
        player = {"player_id": "7", "destination": "New", "portal_position": "WR"}
        games = [{"id": 1, "teams": [{"team": "New", "categories": [
            {"name": "receiving", "types": [{"name": "REC", "athletes": [
                {"id": "8", "stat": "2"}]}]}
        ]}]}]

        result = boxscore_evidence(player, games)

        self.assertEqual(result["status"], "not_listed_unknown_participation")
        self.assertEqual(result["games_with_receiving_category"], 1)

    def test_other_stat_confirms_boxscore_presence(self):
        player = {"player_id": "7", "destination": "New", "portal_position": "TE"}
        games = [{"id": 1, "teams": [{"team": "New", "categories": [
            {"name": "defensive", "types": [{"name": "TOT", "athletes": [
                {"id": "7", "stat": "3"}]}]}
        ]}]}]

        result = boxscore_evidence(player, games)

        self.assertEqual(result["status"], "confirmed_stat_activity")
        self.assertEqual(result["listed_categories"], ["defensive"])
        self.assertEqual(result["game_stat_records"], [
            {"game_id": 1, "category": "defensive", "stat_type": "TOT", "stat": "3"}
        ])

    def test_zero_only_row_does_not_confirm_activity(self):
        player = {"player_id": "7", "destination": "New", "portal_position": "TE"}
        games = [{"id": 1, "teams": [{"team": "New", "categories": [
            {"name": "passing", "types": [{"name": "ATT", "athletes": [
                {"id": "7", "stat": "0"}]}]}
        ]}]}]

        self.assertEqual(boxscore_evidence(player, games)["status"],
                         "listed_zero_only_unknown_participation")
        self.assertTrue(has_nonzero_value("0/1"))

    def test_game_receiving_stats_missing_from_season_are_reported(self):
        games = {"New": [{"id": 1, "teams": [{"team": "New", "categories": [
            {"name": "receiving", "types": [{"name": "REC", "athletes": [
                {"id": "7", "stat": "2"}]}]}
        ]}]}]}

        discrepancies = receiving_reconciliation([], games)

        self.assertEqual(discrepancies, [{"team": "New", "player_id": "7",
                                          "stat_type": "REC", "season_value": None,
                                          "game_total": "2"}])

    def test_zero_requires_box_scores_to_match_team_totals(self):
        schedule = [{"id": 1, "completed": True, "homeTeam": "New", "awayTeam": "Old"}]
        player_games = [{"id": 1, "teams": [{"team": "New", "categories": []}]}]
        team_games = [{"id": 1, "teams": [{"team": "New", "stats": [
            {"category": "completionAttempts", "stat": "0-3"},
            {"category": "netPassingYards", "stat": "0"},
        ]}]}]

        self.assertEqual(verify_team_receiving(schedule, player_games, team_games, "New"), [])
        team_games[0]["teams"][0]["stats"][0]["stat"] = "1-3"
        self.assertEqual(verify_team_receiving(schedule, player_games, team_games, "New")[0]["reason"],
                         "receiving_team_total_mismatch")


if __name__ == "__main__":
    unittest.main()
