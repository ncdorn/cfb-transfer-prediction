import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from diagnose_phase4_labels import balanced_mean, coverage, decompose, zero_pair
from phase2_models import POSITIONS


class LabelDiagnosticTests(unittest.TestCase):
    def test_unknown_pairs_are_not_zeros_and_group_contributions_reproduce_score(self):
        folds = {year: {"rows": [{"player_id": f"{position}:{i}", "position": position,
                                   "targets": [0, 0] if i < 2 else [10, 50], "target_mask": [True, True]}
                                  for position in POSITIONS for i in range(12)]} for year in (2023, 2024)}
        self.assertFalse(zero_pair({"targets": [None, None], "target_mask": [False, False]}))
        self.assertFalse(zero_pair({"targets": [0, None], "target_mask": [True, False]}))
        self.assertEqual(coverage(folds[2023]["rows"])["zero_pairs"], 8)
        reference = {year: np.ones(len(fold["rows"])) for year, fold in folds.items()}
        model = {year: reference[year] + np.array([0.3 if zero_pair(r) else -0.1 for r in fold["rows"]])
                 for year, fold in folds.items()}
        result = decompose(folds, reference, model, 20)
        zero = result["groups"]["verified_zero_pair"]["model_minus_reference_contribution"]["difference"]
        other = result["groups"]["other_labeled_pair"]["model_minus_reference_contribution"]["difference"]
        self.assertAlmostEqual(zero, 0.3 * 2 / 12)
        self.assertAlmostEqual(other, -0.1 * 10 / 12)
        self.assertAlmostEqual(zero + other, result["overall"]["difference"])
        self.assertAlmostEqual(balanced_mean(folds, reference), 1.0)
        # A group absent from one position contributes zero there; it is never assigned a conditional MAE.
        for row in folds[2023]["rows"]:
            if row["position"] == "QB":
                row["targets"] = [10, 50]
        result = decompose(folds, reference, model, 20)
        self.assertEqual(result["groups"]["verified_zero_pair"]["rows_by_year"]["2023"], 6)


if __name__ == "__main__":
    unittest.main()
