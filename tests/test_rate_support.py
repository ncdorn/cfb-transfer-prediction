import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from rate_support import POSITIONS, check_fold, partition_support


def examples(prefix, rows):
    """rows: (position, count, yards) -> {example_id: source row}."""
    return {f"{prefix}{i}": {"example_id": f"{prefix}{i}", "position": p, "targets": [c, y],
                             "target_mask": [True, True]} for i, (p, c, y) in enumerate(rows)}


class RateSupportTests(unittest.TestCase):
    def test_zero_gp_unknown_and_flagged_labels(self):
        ex = examples("e", [("QB", 100, 800), ("QB", 50, 400), ("QB", 0, 0), ("QB", 10, 80)])
        labels = {"e0": {"gp": 10, "flagged": False}, "e1": {"gp": 5, "flagged": True},
                  "e2": {"gp": 0, "flagged": False}}  # e3 has no accepted label
        row = partition_support(list(ex), ex, labels)["QB"]
        self.assertEqual((row["examples"], row["gp_labels"], row["verified_zero_gp"]), (4, 3, 1))
        self.assertEqual((row["rate_pairs"], row["flagged"]), (2, 1))
        self.assertEqual(row["std_ddof0"], {"count_per_game": 0.0, "yards_per_game": 0.0})
        self.assertEqual(partition_support(list(ex), ex, labels, exclude_flagged=True)["QB"]["rate_pairs"], 1)

    def test_fold_failures_for_missing_support_and_degenerate_scales(self):
        rows = [(p, 10 + i, 100 + 10 * i) for p in POSITIONS for i in range(3)]
        train, held = examples("t", rows), examples("h", rows)
        labels = {k: {"gp": 2 + int(k[1:]) % 3, "flagged": False} for k in [*train, *held]}
        partitions = {"transfer_train": list(train), "heldout": list(held)}
        _, failures = check_fold("2023", partitions, {**train, **held}, labels)
        self.assertEqual(failures, [])
        for k in [k for k in train if train[k]["position"] == "TE"]:
            labels[k] = {"gp": None, "flagged": False}
        _, failures = check_fold("2023", partitions, {**train, **held}, labels)
        self.assertTrue(any("TE: 0 training rate pairs" in f for f in failures))
        self.assertTrue(any("TE count_per_game: scale None" in f for f in failures))


if __name__ == "__main__":
    unittest.main()
