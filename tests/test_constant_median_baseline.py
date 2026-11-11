import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from constant_median_baseline import constant, position_medians, totals_pair


def row(position, count, yards, observed=True):
    return {"position": position, "targets": [count, yards] if observed else [None, None],
            "target_mask": [observed, observed]}


class ConstantMedianTests(unittest.TestCase):
    def test_position_medians_ignore_unknown_labels(self):
        training = [row(p, c, 10 * c) for p in ("QB", "RB", "WR", "TE") for c in (1, 2, 9)]
        training.append(row("QB", None, None, observed=False))
        medians = position_medians(training, totals_pair)
        self.assertEqual(medians["QB"], [2.0, 20.0])
        held = [row("TE", 0, 0), row("QB", 5, 5)]
        self.assertEqual(constant(held, medians).tolist(), [[2.0, 20.0], [2.0, 20.0]])

    def test_absent_position_fails(self):
        training = [row(p, 1, 10) for p in ("QB", "RB", "WR")] + [row("TE", None, None, observed=False)]
        with self.assertRaisesRegex(ValueError, "TE"):
            position_medians(training, totals_pair)


if __name__ == "__main__":
    unittest.main()
