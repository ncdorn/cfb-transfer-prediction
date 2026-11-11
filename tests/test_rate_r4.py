import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_rates_r4 as r4
from test_rate_dataset import flat_row


class R4HelperTests(unittest.TestCase):
    def test_history_depth_counts_slots_with_observed_production(self):
        row = flat_row("a", history_gp=5)
        self.assertEqual(r4.history_depth(row), 3)
        row["history_mask"] = [False] * 10 + [False, True, False, False, False]
        self.assertEqual(r4.history_depth(row), 1)
        self.assertFalse(r4.complete_input(row))
        self.assertTrue(r4.complete_input(flat_row("b", history_gp=5)))

    def test_normalized_seed_mean_errors_match_the_rate_score(self):
        rows = [flat_row(p, p, rates=(2.0, 20.0)) for p in r4.POSITIONS]
        scales = np.ones((4, 2))
        seeds = [np.array([[3.0, 20.0]] * 4), np.array([[2.0, 22.0]] * 4)]
        errors = r4.normalized(rows, seeds, scales)
        self.assertTrue(np.allclose(errors, [[0.5, 1.0]] * 4))
        self.assertAlmostEqual(r4.slice_score(rows, errors), 0.75)
        self.assertIsNone(r4.slice_score(rows[:3], errors[:3]))


if __name__ == "__main__":
    unittest.main()
