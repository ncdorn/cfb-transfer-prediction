import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import audit_usage_horizon as audit


def line(team, ca, rush):
    return {"team": team, "stats": [{"category": "completionAttempts", "stat": ca},
                                    {"category": "rushingAttempts", "stat": rush}]}


class UsageHorizonAuditTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = audit.RAW
        audit.RAW = Path(self.tmp.name)

    def tearDown(self):
        audit.RAW = self.old
        self.tmp.cleanup()

    def write_box(self, games):
        audit.box_path(2023, "A").write_text(json.dumps({"url": "u", "retrieved_at": "t", "records": games}))

    def test_box_totals_sum_the_team_line(self):
        self.write_box([{"id": 1, "teams": [line("A", "20-31", "40"), line("B", "10-12", "30")]},
                        {"id": 2, "teams": [line("A", "15-25", "35"), line("C", "1-2", "3")]}])
        self.assertEqual(audit.box_totals(2023, "A"), (2, {"pass": 56, "rush": 75}))

    def test_duplicate_or_missing_team_line_fails(self):
        self.write_box([{"id": 1, "teams": [line("A", "20-31", "40"), line("A", "20-31", "40")]}])
        with self.assertRaises(ValueError):
            audit.box_totals(2023, "A")
        self.write_box([{"id": 1, "teams": [line("B", "20-31", "40")]}])
        with self.assertRaises(ValueError):
            audit.box_totals(2023, "A")

    def test_compare_rules(self):
        # 30 of 100 regular, plus 10 of 20 postseason: shares 0.30 and 0.333 differ by 11%, so discriminating.
        row = audit.compare(0.30, 30, 10, 100, 120)
        self.assertTrue(row["discriminating"])
        self.assertEqual(row["closer"], "regular")
        self.assertEqual(audit.compare(0.34, 30, 10, 100, 120)["closer"], "full")
        self.assertFalse(audit.compare(0.30, 19, 10, 100, 120)["discriminating"])  # under 20 attempts
        self.assertFalse(audit.compare(0.30, 30, 1, 100, 102)["discriminating"])  # shares within 10%
        self.assertNotIn("closer", audit.compare(0.30, 30, 1, 100, 102))
        with self.assertRaises(ValueError):
            audit.compare(0.0, 30, 10, 100, 120)

    def test_verdict_thresholds(self):
        self.assertEqual(audit.verdict(["regular"] * 8 + ["full"] * 2), "regular")
        self.assertEqual(audit.verdict(["full"] * 8 + ["tie"] * 2), "full")
        self.assertEqual(audit.verdict(["regular"] * 7 + ["full"] * 3), "undetermined")
        self.assertEqual(audit.verdict(["full"] * 9), "undetermined")


if __name__ == "__main__":
    unittest.main()
