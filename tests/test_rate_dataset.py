import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import build_rate_dataset as b
import rate_models as rm

GAMES = list(range(100, 112))


def slot(year, offset, school="A", values=(10.0, 50.0), verified=True):
    observed = [v is not None for v in values]
    return {"year": year, "season_offset": offset, "school": school, "values": list(values),
            "observed_mask": observed, "roster_present": school is not None, "roster_verified": verified,
            "padding": False, "sources": []}


def example(year=2023, totals=(24.0, 120.0), pid="1", school="B", cohort="transfer", history=None):
    return {"example_id": f"{cohort}:{year}:{pid}:{school}", "cohort": cohort, "player_id": pid, "player_name": "P",
            "school": school, "outcome_year": year, "position": "WR", "cutoff": f"{year}-08-01T00:00:00Z",
            "history": history or [slot(year - 3, -3), slot(year - 2, -2), slot(year - 1, -1)],
            "destination_year": year - 1, "destination_values": [None] * 6, "destination_sources": [],
            "targets": list(totals), "target_mask": [True, True], "label_status": "observed_season",
            "label_sources": [], "cohort_sources": []}


def record(ex, role="outcome", season=None, school=None, gp=12, status="accepted", values=None, games=None):
    return {"player_id": ex["player_id"], "school": school or ex["school"], "season": season or ex["outcome_year"],
            "uses": [{"example_id": ex["example_id"], "role": role, "values": values or ex["targets"],
                      "observed_mask": [True, True]}],
            "accepted_game_ids": GAMES if games is None else games, "excluded_postseason_game_ids": [],
            "games_played": gp if status == "accepted" else None, "verification_tier": "game_level",
            "label_status": status, "numerator_disagreement": None, "official_source": []}


def index(*records):
    return b.label_index(list(records), 14)


class LabelTests(unittest.TestCase):
    def test_positive_games_with_zero_production_is_a_zero_rate(self):
        ex = example(totals=(0.0, 0.0))
        row = b.outcome(ex, index(record(ex, gp=4)), {2025})
        self.assertEqual((row["rates"], row["rate_mask"], row["rate_pair"]), ([0.0, 0.0], [True, True], True))

    def test_zero_games_leave_rates_undefined(self):
        ex = example(totals=(0.0, 0.0))
        row = b.outcome(ex, index(record(ex, gp=0)), {2025})
        self.assertEqual((row["games_played"], row["games_mask"], row["rate_mask"]), (0, True, [False, False]))
        with self.assertRaises(ValueError):
            b.rates([3.0, 10.0], [True, True], 0)

    def test_unknown_and_conflicting_labels_stay_masked(self):
        ex = example()
        row = b.outcome(ex, index(record(ex, status="validation_disagreement")), {2025})
        self.assertEqual((row["games_played"], row["games_mask"], row["rate_pair"]), (None, False, False))
        self.assertEqual(row["totals"], [24.0, 120.0])  # verified totals survive unknown GP

    def test_horizon_and_count_checks(self):
        ex = example()
        for bad in (record(ex, gp=13), record(ex, gp=12, games=GAMES + GAMES[:1]),
                    record(ex, gp=15, games=list(range(15)))):
            with self.assertRaises(ValueError):
                index(bad)
        post = record(ex)
        post["excluded_postseason_game_ids"] = [GAMES[0]]
        with self.assertRaises(ValueError):
            index(post)
        with self.assertRaises(ValueError):
            index(record(ex), record(ex))

    def test_exact_joins(self):
        ex = example()
        with self.assertRaises(ValueError):  # outcome absent from the inventory
            b.outcome(ex, {}, {2025})
        with self.assertRaises(ValueError):  # totals disagree with the inventoried values
            b.outcome(ex, index(record(ex, values=[25.0, 120.0])), {2025})
        hist = record(ex, role="history", season=2022, school="A", gp=10, values=[11.0, 50.0])
        with self.assertRaises(ValueError):
            b.history_slot(ex, ex["history"][2], index(hist))

    def test_history_rates_and_unverified_slots(self):
        ex = example()
        hist = record(ex, role="history", season=2022, school="A", gp=10, values=[10.0, 50.0])
        good = b.history_slot(ex, ex["history"][2], index(hist))
        self.assertEqual((good["games_played"], good["rates"]), (10, [1.0, 5.0]))
        unverified = slot(2022, -1, verified=False)
        masked = b.history_slot(ex, unverified, index(hist))
        self.assertEqual((masked["games_mask"], masked["games_status"]), (False, "slot_unverified"))

    def test_cutoff_and_reserved_outcomes(self):
        ex = example()
        with self.assertRaises(ValueError):
            b.history_slot(ex, slot(2023, -1), {})
        reserved = example(year=2025)
        row = b.outcome(reserved, {}, {2025})
        self.assertTrue(row["outcome_label_reserved"])
        self.assertEqual((row["totals_mask"], row["games_mask"], row["rate_mask"]), ([False, False], False, [False, False]))
        with self.assertRaises(ValueError):
            b.outcome(reserved, index(record(reserved)), {2025})

    def test_flat_and_sequence_views_agree(self):
        ex = example()
        hist = record(ex, role="history", season=2022, school="A", gp=10, values=[10.0, 50.0])
        built = b.build_example(ex, index(record(ex), hist), {2025})
        flat, sequence = b.views(built, [False] * 6)
        self.assertEqual(flat["history"], [v for s in sequence["history"] for v in s])
        self.assertEqual(flat["history"][10:], [10.0, 50.0, 10, 1.0, 5.0])
        self.assertEqual((flat["targets"], flat["target_mask"]), ([2.0, 10.0, 12], [True, True, True]))

    def test_participation_gates_need_explicit_waivers(self):
        gates = {"a": True, "b": False}
        b.check_gates(gates, {"b": "reason"})
        for waived in ({}, {"a": "passing gate"}, {"c": "unknown gate"}, {"b": ""}, {"b": None}, ["b"]):
            with self.assertRaises(ValueError):
                b.check_gates(gates, waived)


class FoldTests(unittest.TestCase):
    def rows(self):
        out = {}
        for cohort, years in (("transfer", (2021, 2021, 2022, 2022, 2023)), ("same_school", (2019, 2020, 2021, 2022))):
            for i, year in enumerate(years):
                for position in rm.POSITIONS:
                    key = f"{cohort}{position}{i}"
                    out[key] = {"example_id": key, "cohort": cohort, "player_id": key, "outcome_year": year,
                                "position": position, "rate_pair": True, "rates": [1.0 + i, 10.0 * (i + 1)],
                                "games_mask": True, "games_played": 10, "numerator_disagreement": i == 2,
                                "outcome_label_reserved": False}
        return out

    def base(self, rows):
        ids = lambda cohort, first, last: [k for k, r in rows.items() if r["cohort"] == cohort
                                           and first <= r["outcome_year"] <= last]
        partitions = {"transfer_train": ids("transfer", 0, 2022), "heldout": ids("transfer", 2023, 2023),
                      "internal_transfer_train": ids("transfer", 0, 2021),
                      "internal_transfer_validation": ids("transfer", 2022, 2022),
                      "pretraining": ids("same_school", 0, 2022), "internal_pretraining": ids("same_school", 0, 2021),
                      "pretraining_duration_train": ids("same_school", 0, 2021),
                      "pretraining_duration_validation": ids("same_school", 2022, 2022),
                      "internal_pretraining_duration_train": ids("same_school", 0, 2020),
                      "internal_pretraining_duration_validation": ids("same_school", 2021, 2021)}
        return {"2023": {"role": "validation", "athlete_purged_partitions": {}, "partitions": partitions}}

    def test_train_only_population_scales(self):
        rows = self.rows()
        out = b.folds(self.base(rows), rows, {"scale_min_training_rate_pairs": 2})
        scale = out["2023"]["evaluation_rate_scales_ddof0"]["all_accepted"]["QB"]["count_per_game"]
        self.assertAlmostEqual(scale, np.std([1.0, 2.0, 3.0, 4.0]))  # held-out 2023 excluded, ddof=0
        flagged = out["2023"]["evaluation_rate_scales_ddof0"]["excluding_numerator_disagreement"]["QB"]
        self.assertAlmostEqual(flagged["count_per_game"], np.std([1.0, 2.0, 4.0]))
        cohorts = out["2023"]["cohorts"]["excluding_numerator_disagreement"]["transfer_train"]
        self.assertEqual(len(cohorts["games_labels"]), 16)  # the flag removes rate pairs, never GP labels
        self.assertEqual(len(cohorts["rate_pairs"]), 12)
        with self.assertRaises(ValueError):  # one complete pair is below the frozen minimum
            b.rate_scales([rows["transferQB0"]], 2)
        rows["transferQB0"]["rates"] = rows["transferQB1"]["rates"] = [1.0, 10.0]
        with self.assertRaises(ValueError):
            b.rate_scales([rows["transferQB0"], rows["transferQB1"]], 2)

    def test_leakage_and_boundaries_are_rejected(self):
        rows = self.rows()
        cases = [("transfer_train", "transferQB4"),  # held-out season in training
                 ("internal_transfer_train", "transferQB2"),  # internal validation season in internal training
                 ("internal_pretraining", "same_schoolQB3"),  # 2022 crosses the nested pretraining boundary
                 ("pretraining", "transferQB0")]  # wrong cohort
        for name, key in cases:
            base = self.base(rows)
            base["2023"]["partitions"][name].append(key)
            with self.assertRaises(ValueError, msg=name):
                b.folds(base, rows, {"scale_min_training_rate_pairs": 1})
        base = self.base(rows)
        base["2023"]["athlete_purged_partitions"] = {"transfer_train": ["transferQB4"]}
        with self.assertRaises(ValueError):
            b.folds(base, rows, {"scale_min_training_rate_pairs": 1})


def flat_row(key, position="WR", year=2022, rates=(2.0, 20.0), games=10, history_gp=None, totals=(20.0, 200.0)):
    history = [None] * 15
    mask = [False] * 15
    if history_gp is not None:
        history = [10.0, 50.0, history_gp, 10.0 / history_gp, 50.0 / history_gp] * 3
        mask = [True] * 15
    rate_mask = [r is not None for r in rates]
    return {"example_id": key, "cohort": "transfer", "player_id": key, "outcome_year": year, "position": position,
            "season_offsets": [-3, -2, -1], "roster_present": [True] * 3, "roster_verified": [True] * 3,
            "padding_mask": [False] * 3, "destination": [1.0] * 6, "destination_mask": [True] * 6,
            "history": history, "history_mask": mask, "targets": list(rates) + [games],
            "target_mask": rate_mask + [games is not None], "totals": list(totals), "totals_mask": [True, True],
            "numerator_disagreement": False, "outcome_label_reserved": False}


class ModelTests(unittest.TestCase):
    def rows(self):
        out = []
        for i, position in enumerate(rm.POSITIONS * 3):
            out.append(flat_row(f"{position}{i}", position, rates=(1.0 + i, 10.0 + i), games=4 + i % 8,
                                history_gp=5 if (i // 4) % 2 else None))
        return out

    def test_games_inverse_is_bounded(self):
        rows = self.rows()
        transform = rm.TargetTransform().fit(rows, "rates", 14)
        prediction = np.zeros((len(rows), 3))
        prediction[:, 2] = [-100.0, 100.0, 0.0] * 4
        games = transform.inverse(prediction, rows)[:, 2]
        self.assertTrue((games >= 0).all() and (games <= 14).all())
        self.assertEqual((games.min(), games.max()), (0.0, 14.0))

    def test_totals_share_games_labeled_rows(self):
        rows = self.rows() + [flat_row("u", games=None, rates=(None, None))]
        values, masks = rm.task_values(rows, "totals")
        self.assertFalse(masks[-1].any())
        self.assertEqual(len(rm.supervised(rows)), len(rows) - 1)
        self.assertAlmostEqual(values[0, 2], np.log1p(4))

    def test_conversion_requires_positive_converter_games(self):
        with self.assertRaises(ValueError):
            rm.totals_to_rates(np.ones((2, 2)), np.array([1.0, 0.5]))
        rows = self.rows()
        converter = rm.GamesConverter().fit(rows, 1.0, 14)
        games = converter.predict(rows)
        self.assertTrue((games >= 1).all() and (games <= 14).all())

    def test_masked_loss_ignores_unobserved_targets(self):
        prediction = torch.tensor([[0.0, 0.0, 0.0], [5.0, 5.0, 5.0]])
        target = torch.zeros(2, 3)
        mask = torch.tensor([[True, True, True], [False, False, False]])
        self.assertEqual(float(rm.weighted_huber(prediction, target, mask, [0.5, 0.5, 0.1])), 0.0)
        with self.assertRaises(ValueError):
            rm.weighted_huber(prediction, target, torch.zeros(2, 3, dtype=torch.bool), [0.5, 0.5, 0.1])

    def test_persistence_uses_history_then_training_median(self):
        rows = self.rows()
        rates, games, medians = rm.persistence(rows, [rows[0], rows[4]])
        self.assertEqual(rates[0].tolist(), medians["QB"][:2])  # no history
        self.assertEqual(rates[1].tolist(), [2.0, 10.0])  # last verified slot rate
        self.assertEqual(games[1], 5.0)

    def test_scales_and_score_use_complete_pairs(self):
        rows = self.rows()
        scales = rm.evaluation_scales(rows)
        truth = np.array([r["targets"][:2] for r in rows])
        perfect = rm.rate_metrics(rows, truth, np.array([r["targets"][2] for r in rows], float), scales)
        self.assertEqual(perfect["primary_rate_score"], 0.0)
        with self.assertRaises(ValueError):
            rm.evaluation_scales(rows[:4])

    def test_preprocessor_has_five_fields_per_slot(self):
        rows = self.rows()
        features = rm.RatePreprocessor().fit(rows, rows, 3, True).features(rows)
        self.assertEqual(features["sequence"].shape, (len(rows), 3, rm.SLOT_FEATURES))
        self.assertEqual(features["destination"].shape, (len(rows), 12))

    def test_loader_drops_reserved_rows(self):
        rows = self.rows() + [{**flat_row("r", year=2025), "outcome_label_reserved": True}]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "flat.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            manifest = {"dataset_version": "regular-season-rates-v1", "schema": {"games_max": 14},
                        "outputs": {"flat.jsonl": {"sha256": rm.digest(path)}}}
            (Path(directory) / "manifest.json").write_text(json.dumps(manifest))
            _, loaded = rm.load_dataset(directory)
        self.assertNotIn("r", loaded)
        self.assertEqual(len(loaded), len(rows) - 1)

    def test_tabular_targets_skip_unobserved_rows_and_trees_select_staged_duration(self):
        rows = self.rows() + [flat_row("z", games=0, rates=(None, None))]
        pre = rm.RatePreprocessor().fit(rows, rows, 3, True)
        transform = rm.TargetTransform().fit(rows, "rates", 14)
        ridge = rm.fit_tabular("ridge", {"alpha": 1.0}, pre, transform, rows, 0, None)
        self.assertEqual([m.n_features_in_ for m in ridge], [pre.tabular(rows).shape[1]] * 3)
        rates, games = rm.predict_tabular(ridge, pre, transform, rows)
        self.assertEqual(rates.shape, (len(rows), 2))
        self.assertTrue((games >= 0).all() and (games <= 14).all())
        trees = rm.fit_tabular("boosted_tree", {"max_leaf_nodes": 3, "l2_regularization": 10.0}, pre, transform,
                               rows, 0, 4)
        duration, curve = rm.tree_duration(trees, pre, transform, rows, rm.evaluation_scales(rows))
        self.assertEqual(len(curve), 4)
        self.assertEqual(curve[duration - 1]["validation_rate_score"], min(c["validation_rate_score"] for c in curve))


if __name__ == "__main__":
    unittest.main()
