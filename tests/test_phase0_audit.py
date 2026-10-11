import unittest

from scripts.phase0_audit import analyze


class Phase0AuditTests(unittest.TestCase):
    def test_links_only_matching_roster_ids_and_keeps_missing_stats_unknown(self):
        portal = [
            {"firstName": "Ann", "lastName": "Example", "origin": "Old",
             "destination": "New", "position": "QB", "transferDate": None},
            {"firstName": "Ben", "lastName": "Example", "origin": "Old",
             "destination": "New", "position": "RB", "transferDate": None},
        ]
        origin_roster = [
            {"id": "1", "firstName": "Ann", "lastName": "Example", "team": "Old"},
            {"id": "2", "firstName": "Ben", "lastName": "Example", "team": "Old"},
        ]
        destination_roster = [
            {"id": "1", "firstName": "Ann", "lastName": "Example", "team": "New"},
            {"id": "3", "firstName": "Ben", "lastName": "Example", "team": "New"},
        ]
        stats = [
            {"playerId": "1", "team": "New", "category": "passing", "statType": "ATT"},
            {"playerId": "1", "team": "New", "category": "passing", "statType": "YDS"},
        ]
        result = analyze(portal, {"Old"}, {"New"}, origin_roster, destination_roster, stats)

        self.assertEqual(result["counts"]["roster_id_linked"], 1)
        self.assertEqual(result["counts"]["roster_id_disagreement"], 1)
        self.assertEqual(result["counts"]["linked_with_stat_rows"], 1)
        self.assertEqual(result["stat_field_player_counts"]["QB"]["passing:ATT"], 1)
        self.assertEqual(len(result["unresolved"]), 1)


if __name__ == "__main__":
    unittest.main()
