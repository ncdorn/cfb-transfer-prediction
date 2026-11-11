import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_usage_dataset as bu
import rate_models as rm
import run_rates
import run_rates_usage as ru
import team_regular_totals as tt
from test_rate_dataset import flat_row


def rows():
    out = []
    for i, position in enumerate(rm.POSITIONS * 4):
        row = flat_row(f"{position}{i}", position, rates=(1.0 + i, 10.0 + i), games=4 + i % 8,
                       history_gp=5 if i % 3 else None)
        if row["history_mask"][0] and i >= 8:
            row["history"][0], row["history_mask"][0] = None, False
        out.append(row)
    return out


def widened(row, shares=(0.2, 0.3)):
    history, mask = [], []
    for s in range(3):
        base = slice(s * 5, (s + 1) * 5)
        observed = any(row["history_mask"][base])
        history += row["history"][base] + (list(shares) if observed else [None, None])
        mask += row["history_mask"][base] + [observed, observed]
    return {**row, "history": history, "history_mask": mask}


class SharePreprocessorTests(unittest.TestCase):
    def test_five_fields_reproduce_rate_preprocessor(self):
        data = rows()
        for history, context in ((1, False), (3, True)):
            expected = rm.RatePreprocessor().fit(data, data, history, context)
            share = type("Five", (ru.SharePreprocessor,), {"fields": 5})().fit(data, data, history, context)
            a, b = expected.features(data), share.features(data)
            for k in a:
                np.testing.assert_array_equal(a[k], b[k])
            np.testing.assert_array_equal(expected.tabular(data), share.tabular(data))

    def test_seven_fields_widen_each_slot(self):
        data = [widened(r) for r in rows()]
        features = ru.SharePreprocessor().fit(data, data, 3, False).features(data)
        self.assertEqual(features["sequence"].shape[1:], (3, 2 * 7 + 3))
        self.assertEqual(features["player"].shape[1], 3 * (2 * 7 + 3) + 4)

    def test_base_view_drops_shares(self):
        row = rows()[1]
        self.assertEqual(ru.base_view(widened(row)), row)

    def test_preprocessor_swap_is_restored(self):
        with ru.preprocessor(ru.SharePreprocessor):
            self.assertIs(run_rates.RatePreprocessor, ru.SharePreprocessor)
            with self.assertRaises(RuntimeError):
                with ru.preprocessor(ru.SharePreprocessor):
                    pass
        self.assertIs(run_rates.RatePreprocessor, rm.RatePreprocessor)


class ShareTests(unittest.TestCase):
    team = {"status": "complete", "pass_attempts": 400, "completions": 250, "net_passing_yards": 3000,
            "rushing_attempts": 450, "rushing_yards": 2000}

    def slot(self, **kw):
        return {"year": 2022, "school": "A", "roster_verified": True, "values": [100.0, 600.0],
                "observed_mask": [True, True], **kw}

    def test_denominators_by_position(self):
        teams = {("A", 2022): self.team}
        self.assertEqual(bu.slot_shares(self.slot(), "QB", 2023, teams)[0], [0.25, 0.2])
        self.assertEqual(bu.slot_shares(self.slot(), "RB", 2023, teams)[0], [100 / 450, 0.3])
        self.assertEqual(bu.slot_shares(self.slot(), "WR", 2023, teams)[0], [0.4, 0.2])

    def test_masks(self):
        teams = {("A", 2022): self.team, ("B", 2022): {**self.team, "status": "incomplete"},
                 ("C", 2022): {**self.team, "rushing_yards": 0}}
        self.assertEqual(bu.slot_shares(self.slot(roster_verified=False), "QB", 2023, teams)[2], "slot_unverified")
        self.assertEqual(bu.slot_shares(self.slot(school="Z"), "QB", 2023, teams)[2], "no_fbs_team_totals")
        self.assertEqual(bu.slot_shares(self.slot(school="B"), "QB", 2023, teams)[2], "team_totals_incomplete")
        values, masks, reason = bu.slot_shares(self.slot(school="C"), "RB", 2023, teams)
        self.assertEqual((values[1], masks, reason), (None, [True, False], "partial"))
        values, masks, _ = bu.slot_shares(self.slot(values=[None, 600.0], observed_mask=[False, True]), "QB", 2023, teams)
        self.assertEqual((values[0], masks), (None, [False, True]))

    def test_slot_at_outcome_season_fails(self):
        with self.assertRaises(ValueError):
            bu.slot_shares(self.slot(year=2023), "QB", 2023, {})


def game(gid, home, away, completed=True):
    return {"id": gid, "homeTeam": home, "awayTeam": away, "homeClassification": "fbs",
            "awayClassification": "fbs", "completed": completed}


def box(gid, *teams):
    return {"id": gid, "teams": [{"team": t, "stats": [
        {"category": "completionAttempts", "stat": "10-20"}, {"category": "netPassingYards", "stat": "150"},
        {"category": "rushingAttempts", "stat": "30"}, {"category": "rushingYards", "stat": "120"}]} for t in teams]}


class TeamTotalsTests(unittest.TestCase):
    def test_complete_and_incomplete(self):
        games = [game(1, "A", "B"), game(2, "A", "C"), game(3, "B", "C", completed=False)]
        out = {r["school"]: r for r in tt.season_totals(2022, games, [box(1, "A", "B"), box(2, "A")])}
        self.assertEqual(out["A"]["status"], "complete")
        self.assertEqual((out["A"]["games"], out["A"]["pass_attempts"], out["A"]["completions"]), (2, 40, 20))
        self.assertEqual(out["C"]["status"], "incomplete")
        self.assertNotIn("pass_attempts", out["C"])
        self.assertEqual(out["B"]["status"], "complete")  # the uncompleted game is not expected

    def test_box_outside_schedule_or_conflict(self):
        out = {r["school"]: r for r in tt.season_totals(2022, [game(1, "A", "B")], [box(1, "A", "B"), box(9, "A")])}
        self.assertEqual(out["A"]["status"], "incomplete")
        with self.assertRaises(ValueError):
            tt.season_totals(2022, [game(1, "A", "B")], [box(1, "A", "B"), box(1, "A")])
        stub = {"id": 1, "teams": [{"team": "A", "stats": [{"category": "sacks", "stat": "2"}]}, box(1, "B")["teams"][0]]}
        out = {r["school"]: r for r in tt.season_totals(2022, [game(1, "A", "B")], [stub])}
        self.assertEqual((out["A"]["status"], out["B"]["status"]), ("incomplete", "complete"))
        with self.assertRaises(ValueError):
            tt.line_totals({"stats": [{"category": "completionAttempts", "stat": "10/20"}]})


if __name__ == "__main__":
    unittest.main()
