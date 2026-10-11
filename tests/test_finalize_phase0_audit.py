import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from finalize_phase0_audit import game_validation, player_game_values


class FinalizePhase0AuditTests(unittest.TestCase):
    def test_missing_qb_zero_requires_all_team_attempts_reconciled(self):
        schedule = [{"id": 1, "completed": True, "homeTeam": "New", "awayTeam": "Old"}]
        players = [{"id": 1, "teams": [{"team": "New", "categories": [{"name": "passing", "types": [
            {"name": "C/ATT", "athletes": [{"id": "8", "stat": "1/3"}]},
            {"name": "YDS", "athletes": [{"id": "8", "stat": "12"}]},
        ]}]}]}]
        teams = [{"id": 1, "teams": [{"team": "New", "stats": [
            {"category": "completionAttempts", "stat": "1-3"},
            {"category": "netPassingYards", "stat": "12"},
        ]}]}]

        self.assertEqual(game_validation(schedule, players, teams, "New", "passing"), [])
        values, games = player_game_values(players, "New", "7", "passing")
        self.assertEqual((values["C/ATT"], values["YDS"], games), (0, 0, 0))
        teams[0]["teams"][0]["stats"][0]["stat"] = "1-4"
        self.assertEqual(game_validation(schedule, players, teams, "New", "passing")[0]["reason"],
                         "player_team_total_mismatch")

    def test_rushing_yards_and_carries_aggregate_for_player(self):
        players = [{"id": 1, "teams": [{"team": "New", "categories": [{"name": "rushing", "types": [
            {"name": "CAR", "athletes": [{"id": "7", "stat": "2"}]},
            {"name": "YDS", "athletes": [{"id": "7", "stat": "-3"}]},
        ]}]}]}]
        values, games = player_game_values(players, "New", "7", "rushing")
        self.assertEqual((values["CAR"], values["YDS"], games), (2, -3, 1))


if __name__ == "__main__":
    unittest.main()
