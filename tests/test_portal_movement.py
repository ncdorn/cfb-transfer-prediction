import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from portal_movement import arrival_index, example_features, fbs_means, group_index, moves, team_counts

GROUPS = group_index(json.loads((Path(__file__).resolve().parents[1] / "config/portal_movement.json").read_text())
                     ["position_groups"])
FIELDS = ["arrivals", "departures", "departures_destination_unknown"]


def entry(first, origin, destination, position="WR", date="2023-01-10T00:00:00.000Z"):
    return {"season": 2023, "firstName": first, "lastName": "Player", "position": position,
            "origin": origin, "destination": destination, "transferDate": date}


def features(records, row, fbs=("Dest", "Elsewhere")):
    current, dropped = moves(records, 2023, GROUPS)
    counts = team_counts(current)
    return example_features(row, arrival_index(current), counts, FIELDS, fbs_means(counts, {2023: set(fbs)}, FIELDS)), dropped


def row(first, school="Dest", position="WR"):
    return {"example_id": f"transfer:2023:{first}:{school}", "outcome_year": 2023, "school": school,
            "position": position, "player_name": f"{first} Player"}


class PortalMovementTests(unittest.TestCase):
    def test_counts_exclude_self_late_entries_and_reentries(self):
        records = [entry("Self", "Origin", "Dest"), entry("Other", "Elsewhere", "Dest"),
                   entry("Late", "Elsewhere", "Dest", date="2023-08-01T00:00:00.000Z"),
                   entry("Gone", "Dest", "Far"), entry("Unknown", "Dest", None),
                   entry("Back", "Dest", "Dest"), entry("Lineman", "Elsewhere", "Dest", position="OT")]
        result, dropped = features(records, row("Self"))
        self.assertEqual(result["values"], [1, 2, 1])
        self.assertFalse(result["own_entry_reentry"])
        self.assertEqual((dropped["on_or_after_cutoff"], dropped["reentry_origin_equals_destination"]), (1, 1))

    def test_relative_values_subtract_the_fbs_group_mean(self):
        # WR team arrivals: Dest 2, Elsewhere 0, Quiet 0 (no record counts 0) -> mean 2/3; departures: Elsewhere 2
        records = [entry("Self", "Origin", "Dest"), entry("Other", "Elsewhere", "Dest"), entry("Gone", "Elsewhere", "Far"),
                   entry("Lineman", "Elsewhere", "Dest", position="OT")]
        result, _ = features(records, row("Self"), fbs=("Dest", "Elsewhere", "Quiet"))
        self.assertEqual(result["values"], [1, 0, 0])
        for got, want in zip(result["relative_values"], [1 - 2 / 3, 0 - 2 / 3, 0.0]):
            self.assertAlmostEqual(got, want)

    def test_reentry_example_subtracts_nothing(self):
        result, _ = features([entry("Self", "Dest", "Dest"), entry("Other", "Elsewhere", "Dest")], row("Self"))
        self.assertTrue(result["own_entry_reentry"])
        self.assertEqual(result["values"], [1, 0, 0])

    def test_repeat_records_collapse_and_ambiguous_groups_are_dropped(self):
        records = [entry("Self", "Origin", "Dest"), entry("Twice", "Elsewhere", None),
                   entry("Twice", "Elsewhere", "Dest"), entry("Mixed", "Dest", None, position="LB"),
                   entry("Mixed", "Dest", None, position="WR")]
        result, dropped = features(records, row("Self"))
        self.assertEqual(result["values"], [1, 0, 0])
        self.assertEqual((dropped["collapsed_repeat_records"], dropped["ambiguous_position_group"]), (2, 1))

    def test_failures_are_loud(self):
        with self.assertRaises(ValueError):
            moves([entry("X", "A", "B", position="XX")], 2023, GROUPS)
        with self.assertRaises(ValueError):
            moves([entry("X", "A", "B", date=None)], 2023, GROUPS)
        with self.assertRaises(ValueError):
            moves([entry("X", "A", "B"), entry("X", "A", "C")], 2023, GROUPS)
        with self.assertRaises(ValueError):
            features([entry("Other", "Origin", "Dest")], row("Self"))
        with self.assertRaises(ValueError):
            features([entry("Self", "Origin", "Dest", position="RB")], row("Self"))
        with self.assertRaises(ValueError):  # same name from two origins: own entry is ambiguous
            features([entry("Self", "Origin", "Dest"), entry("Self", "Other", "Dest")], row("Self"))
        with self.assertRaises(ValueError):
            moves([{**entry("X", "A", "B"), "season": 2022}], 2023, GROUPS)


if __name__ == "__main__":
    unittest.main()
