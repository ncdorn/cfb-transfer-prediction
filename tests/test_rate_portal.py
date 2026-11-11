import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import rate_models as rm
import run_rates_portal as rp
from test_rate_dataset import flat_row


def rows():
    out = {}
    for i, position in enumerate(rm.POSITIONS * 4):
        row = flat_row(f"{position}{i}", position, rates=(1.0 + i, 10.0 + i), history_gp=5)
        row["destination"] = [float(i + j) for j in range(6)]
        out[row["example_id"]] = row
    same = flat_row("same", "QB", history_gp=5)
    same.update(cohort="same_school", destination=[None] * 6, destination_mask=[False] * 6)
    out["same"] = same
    return out


def features(base):
    return {k: {"example_id": k, "outcome_year": 2022, "position_group": r["position"], "values": [3, 5, 1], "relative_values": [0.5, -1.25, 0.1],
                "mask": [True] * 3, "own_entry_reentry": False} for k, r in base.items() if r["cohort"] == "transfer"}


class PortalArmTests(unittest.TestCase):
    def test_arms_append_exactly_their_columns(self):
        base = rows()
        feats = features(base)
        expected = {"baseline": [], "departures_only": [-1.25], "portal": [0.5, -1.25, 0.1], "portal_raw": [3, 5, 1]}
        for arm, added in expected.items():
            out = rp.arm_rows(base, feats, arm)
            row = out["QB0"]
            self.assertEqual(row["destination"], base["QB0"]["destination"] + added)
            self.assertEqual(row["destination_mask"], [True] * (6 + len(added)))
            self.assertEqual(out["same"]["destination"], [None] * (6 + len(added)))
            self.assertEqual(out["same"]["destination_mask"], [False] * (6 + len(added)))
            self.assertEqual({k: {f: v for f, v in r.items() if not f.startswith("destination")} for k, r in out.items()},
                             {k: {f: v for f, v in r.items() if not f.startswith("destination")} for k, r in base.items()})
        self.assertEqual(rp.arm_rows(base, feats, "baseline"), base)

    def test_joins_fail_loudly(self):
        base = rows()
        feats = features(base)
        missing = dict(feats)
        missing.pop("QB0")
        with self.assertRaises(ValueError):
            rp.arm_rows(base, missing, "portal")
        orphan = {**feats, "other": {**feats["QB0"], "example_id": "other"}}
        with self.assertRaises(ValueError):
            rp.arm_rows(base, orphan, "portal")
        rp.arm_rows(base, {**feats, "late": {**feats["QB0"], "outcome_year": 2025}}, "portal")  # reserved rows ignored
        with self.assertRaises(ValueError):
            rp.arm_rows(base, {**feats, "QB0": {**feats["QB0"], "position_group": "WR"}}, "portal")
        wide = {k: {**r, "destination": r["destination"] + [1.0]} for k, r in base.items()}
        with self.assertRaises(ValueError):
            rp.arm_rows(wide, feats, "baseline")

    def test_preprocessor_reads_the_appended_columns_only_with_context(self):
        base = rows()
        out = rp.arm_rows(base, features(base), "departures_only")
        player_rows = [r for r in out.values()]
        transfers = [r for r in out.values() if r["cohort"] == "transfer"]
        with_context = rm.RatePreprocessor().fit(player_rows, transfers, 3, True).features(transfers)
        self.assertEqual(with_context["destination"].shape[1], 2 * 7)
        without = rm.RatePreprocessor().fit(player_rows, transfers, 3, False)
        reference = rm.RatePreprocessor().fit(list(base.values()), [r for r in base.values() if r["cohort"] == "transfer"],
                                              3, False)
        self.assertEqual(without.metadata(), reference.metadata())
        self.assertTrue(np.array_equal(without.features(transfers)["player"],
                                       reference.features([base[r["example_id"]] for r in transfers])["player"]))

    def test_pretraining_must_match_across_arms(self):
        item = {"family": "gru", "configuration_index": 0, "year": 2023, "internal": False, "seed": 0}
        reports = [{**item, "arm": arm, "checkpoint_sha256": "a"} for arm in rp.ARMS]
        self.assertEqual(rp.check_pretraining(reports), 1)
        with self.assertRaises(ValueError):
            rp.check_pretraining(reports[:-1] + [{**reports[-1], "checkpoint_sha256": "b"}])
        with self.assertRaises(ValueError):
            rp.check_pretraining(reports[:-1])
        self.assertEqual(rp.check_pretraining(reports[:2], rp.ARMS[:2]), 1)


if __name__ == "__main__":
    unittest.main()
