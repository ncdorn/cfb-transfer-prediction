import copy
import argparse
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import rate_history_augmentation as aug
import rate_models as rm
import run_rates_augmentation as runner
from test_rate_dataset import flat_row


def fixture(n=8):
    rows = [flat_row(f"{p}{i}", p, rates=(i + 1., 10. + i), games=2 + i % 10,
                     history_gp=4 + i % 8 if i % 3 else None) for i, p in enumerate(rm.POSITIONS * n)]
    pre = rm.RatePreprocessor().fit(rows, [], 3, False)
    transform = rm.TargetTransform().fit(rows, "rates", 14)
    return rows, pre, transform


def tensors(pre, rows):
    return {k: torch.from_numpy(v) for k, v in pre.features(rows).items()}


class AugmentationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_truncation_preserves_calendar_roster_and_most_recent_slot(self):
        rows, pre, _ = fixture(100)
        features = tensors(pre, rows)
        original = {k: v.clone() for k, v in features.items()}
        torch.manual_seed(3)
        result = aug.augment(features, torch.tensor(pre.mean.reshape(4, 3, 5)),
                             torch.tensor(pre.scale.reshape(4, 3, 5)), "truncate")
        self.assertTrue(torch.equal(result["sequence"][:, 2], original["sequence"][:, 2]))
        self.assertTrue(torch.equal(result["sequence"][:, :, 10:], original["sequence"][:, :, 10:]))
        self.assertFalse(torch.equal(result["sequence"], original["sequence"]))
        self.assertTrue(all(torch.equal(features[k], v) for k, v in original.items()))
        self.assertTrue(torch.equal(result["player"][:, :-4], result["sequence"].reshape(len(rows), -1)))
        self.assertTrue(torch.equal(result["missing"], ~result["sequence"][:, :, 5:10].bool().any(dim=(1, 2))))

    def test_noise_preserves_masks_gp_and_total_rate_consistency(self):
        rows, pre, _ = fixture()
        features = tensors(pre, rows)
        means = torch.tensor(pre.mean.reshape(4, 3, 5), dtype=torch.float32)
        scales = torch.tensor(pre.scale.reshape(4, 3, 5), dtype=torch.float32)
        torch.manual_seed(5)
        changed = aug.augment(features, means, scales, "noise")
        sequence = changed["sequence"]
        self.assertTrue(torch.equal(sequence[:, :, 5:], features["sequence"][:, :, 5:]))
        self.assertTrue(torch.equal(sequence[:, :, 2], features["sequence"][:, :, 2]))
        raw = sequence[:, :, :5] * scales[features["positions"]] + means[features["positions"]]
        observed = sequence[:, :, 5:10].bool().all(dim=2)
        self.assertTrue(torch.allclose(raw[:, :, 0][observed] / raw[:, :, 2][observed], raw[:, :, 3][observed], atol=1e-5))
        self.assertTrue(torch.allclose(raw[:, :, 1][observed] / raw[:, :, 2][observed], raw[:, :, 4][observed], atol=1e-5))
        missing = ~sequence[:, :, 5:10].bool()
        self.assertTrue(torch.equal(sequence[:, :, :5][missing], features["sequence"][:, :, :5][missing]))

    def test_augmented_network_has_identical_eval_state_and_no_random_eval(self):
        rows, pre, _ = fixture()
        x = tensors(pre, rows)
        plain = rm.build_network(runner.FINE_SETTINGS, x, "gru")
        model = aug.AugmentedNetwork(runner.FINE_SETTINGS, x, pre, "pretraining_views")
        self.assertEqual(list(plain.state_dict()), list(model.state_dict()))
        model.load_state_dict(plain.state_dict())
        plain.eval()
        model.eval()
        state = torch.random.get_rng_state().clone()
        self.assertTrue(torch.equal(plain(x), model(x)))
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))

    def test_reference_matches_original_and_augmented_training_is_deterministic(self):
        rows, pre, transform = fixture(3)
        original = copy.deepcopy(rows)
        budget = {"max_parameters_per_model": 100000, "batch_size": 8}
        def train(function, policy=None):
            return function(runner.FINE_SETTINGS, pre, transform, rows, 0, 3, budget, [0.5, 0.5, 0.1],
                            **({"policy": policy} if policy is not None else {}))
        base, a = train(aug.ORIGINAL_TRAIN)
        ref, b = train(aug.train, "none")
        self.assertEqual(a["curve"], b["curve"])
        self.assertTrue(all(torch.equal(base.state_dict()[k], ref.state_dict()[k]) for k in base.state_dict()))
        for policy in ("truncate", "noise", "pretraining_views"):
            first, a = train(aug.train, policy)
            second, b = train(aug.train, policy)
            self.assertEqual(a["curve"], b["curve"])
            self.assertTrue(all(torch.equal(first.state_dict()[k], second.state_dict()[k]) for k in first.state_dict()))
            self.assertEqual(a["supervised_rows"], len(rows) * (2 if policy == "pretraining_views" else 1))
        self.assertEqual(rows, original)

    def test_unknown_policy_and_schema_fail_loudly(self):
        rows, pre, _ = fixture()
        features = tensors(pre, rows)
        with self.assertRaises(ValueError):
            aug.augment(features, None, None, "unknown")
        features["sequence"] = features["sequence"][:, :1]
        with self.assertRaises(ValueError):
            aug.augment(features, None, None, "truncate")


class ContractTests(unittest.TestCase):
    def test_failed_pilot_keeps_prior_compute_and_passes_shared_deadline(self):
        config = {"prior_run": "unused"}
        budget = {"pilot_device_hours": 0.5}
        source = {"cumulative_pilot_hours": 0.003}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prior = root / "prior.json"
            prior.write_text(json.dumps({"status": "failed", "test_2025_evaluated": False,
                                         "prior_run_sha256": "prior", "cumulative_pilot_hours": 0.1}))
            args = argparse.Namespace(config=root / "config.json", output_dir=root / "pilot", prior_pilot=prior)
            rows, _, _ = fixture()
            ctx = {"folds": {2024: {"part": {"internal_transfer_train": rows,
                                              "pretraining_duration_train": rows}}}}
            seen = []
            def fail(*args, **kwargs):
                seen.append(kwargs["deadline"])
                raise RuntimeError("synthetic training failure")
            with patch.object(runner, "load_inputs", return_value=(config, {"loss": {"target_weights": [.5,.5,.1]}},
                              budget, {}, {}, source, {}, {})), \
                    patch.object(runner, "provenance", return_value={"prior_run_sha256": "prior"}), \
                    patch.object(runner, "context", return_value=ctx), patch.object(aug, "train", side_effect=fail):
                with self.assertRaisesRegex(RuntimeError, "synthetic training failure"):
                    runner.pilot(args)
            result = json.loads((args.output_dir / "pilot.json").read_text())
            self.assertEqual(result["status"], "failed")
            self.assertGreaterEqual(result["cumulative_pilot_hours"], 0.1)
            self.assertEqual(len(seen), 1)
            self.assertIsInstance(seen[0], float)

    def test_reserved_outcome_is_rejected_before_source_runs_are_read(self):
        config = json.loads((ROOT / "config/regular_season_rates_augmentation.json").read_text())
        config["status"] = "frozen"
        runner.validate_config(config)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "dev.json").write_text(json.dumps({"dataset_dir": "unused", "dataset_version": "test"}))
            (root / "budget.json").write_text(json.dumps({"compute_budget": {}}))
            config.update(development_config=str(root / "dev.json"), budget_contract=str(root / "budget.json"), pinned_inputs={})
            path = root / "config.json"
            path.write_text(json.dumps(config))
            with patch.object(runner.models, "load_dataset", return_value=({}, {"bad": {
                    "outcome_year": 2025, "outcome_label_reserved": True}})):
                with self.assertRaisesRegex(ValueError, "Reserved outcomes"):
                    runner.load_inputs(path)

    def test_adoption_requires_each_year_and_both_grouped_intervals(self):
        ctx = {"folds": {}}
        groups = {}
        fits = []
        for year in (2023, 2024):
            rows = [flat_row(f"{p}{year}", p, year=year, rates=(1., 10.)) for p in rm.POSITIONS]
            ctx["folds"][year] = {"part": {"heldout": rows}, "scales": {"all_accepted": {"outer": np.ones((4, 2))}}}
            for arm in runner.ARMS:
                value = {"reference": 2., "history_truncation": 1.5 if year == 2023 else 2.5,
                         "input_noise": 1.7, "expanded_pretraining": 1.6}[arm]
                records = [{"example_id": r["example_id"], "rates": [value, 10. + value - 1.]} for r in rows]
                groups[(arm, 0, year)] = {s: records for s in (0, 1, 2)}
                for seed in (0, 1, 2):
                    fits.append({"variant": arm, "year": year, "seed": seed, "duration": 5,
                                 "metrics": {"primary_rate_score": value - 1, "games_played": {"mae": 1.},
                                             "sensitivity": {"excluding_numerator_disagreement": {"primary_rate_score": value - 1}}}})
        config = {"bootstrap": {"repetitions": 1000, "groupings": ["athlete", "destination"]}}
        intervals = {g: {"interval_95_percentile": [-1., -0.1]} for g in ("athlete", "destination")}
        with patch.object(runner, "intervals", return_value=intervals):
            result = runner.report(config, {}, ctx, fits, groups)
        self.assertFalse(result["variants"]["history_truncation"]["comparison"]["eligible"])
        self.assertEqual(result["selected_arm"], "expanded_pretraining")
        intervals["destination"]["interval_95_percentile"] = [-1., 0.1]
        with patch.object(runner, "intervals", return_value=intervals):
            result = runner.report(config, {}, ctx, fits, groups)
        self.assertEqual(result["selected_arm"], "reference")

    def test_synthetic_end_to_end_reloads_all_checkpoints_and_rejects_wrong_outer_policy(self):
        dev = json.loads((ROOT / "config/regular_season_rates_dev_v2.json").read_text())
        budget = {"max_parameters_per_model": 100000, "batch_size": 64, "max_transfer_epochs": 3,
                  "max_pretraining_epochs": 2, "development_device_hours": 12}
        def new_context(*args):
            def rows(cohort, years):
                result = []
                for y in years:
                    for p in rm.POSITIONS:
                        for i in range(6):
                            r = flat_row(f"{cohort}:{y}:{p}{i}:Team{i}", p, y, rates=(i+1., 10.+i), history_gp=10)
                            r["cohort"] = cohort
                            result.append(r)
                return result
            folds = {}
            for year in (2023, 2024):
                part = {"heldout": rows("transfer", [year]), "transfer_train": rows("transfer", range(2021, year)),
                        "internal_transfer_train": rows("transfer", range(2021, year-1)),
                        "internal_transfer_validation": rows("transfer", [year-1])}
                for prefix, boundary in (("", year), ("internal_", year-1)):
                    part.update({prefix+"pretraining": rows("same_school", range(2018, boundary)),
                                 prefix+"pretraining_duration_train": rows("same_school", range(2018, boundary-1)),
                                 prefix+"pretraining_duration_validation": rows("same_school", [boundary-1])})
                scales = {v: {k: rm.evaluation_scales(part[n]) for k, n in (
                    ("outer", "transfer_train"), ("inner", "internal_transfer_train"))} for v in runner.rates.VARIANTS}
                folds[year] = {"part": part, "scales": scales}
            return {"config": dev, "budget": budget, "minimum": 2, "transforms": {}, "folds": folds, "deadline": None}
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            ctx = new_context()
            ctx.update(checkpoints=source, pretraining_dir=source)
            base = {}
            pretraining = []
            for year in (2023, 2024):
                for seed in (0, 1, 2):
                    for stage in ("inner", "outer"):
                        state, record = runner.rates.pretrain(ctx, "gru", 2, runner.PRE_SETTINGS, year, stage=="inner", seed)
                        base[(year,stage,seed)] = (state, record)
                        pretraining.append(record)
            originals = []
            with (source / "predictions.jsonl").open("w") as stream:
                ctx["stream"] = stream
                for year in (2023, 2024):
                    for seed in (0, 1, 2):
                        fit, _, _ = runner.tuning.neural_fit(ctx, "gru_pretrained_h3_player", "rates_pretrained", False,
                            8, runner.FINE_SETTINGS, year, seed, {stage:base[(year,stage,seed)] for stage in ("inner","outer")})
                        originals.append(fit)
            config = {"tuning_run": str(source / "run.json"), "bootstrap": {"repetitions": 1000,
                                                                                 "groupings": ["athlete","destination"]}}
            provenance = {"config_sha256":"config", "prior_run_sha256":"prior", "scripts":{}, "versions":{}}
            pilot = root / "pilot.json"
            pilot.write_text(json.dumps({**provenance, "status":"complete", "estimated_hours_with_2x_margin":0.001,
                                         "cumulative_pilot_hours":0.003}))
            args = argparse.Namespace(config=root / "config.json", output_dir=root / "run", pilot=pilot, prior_failed_run=None)
            inputs = (config, dev, budget, {}, {}, {"pretraining":pretraining}, {"fits":originals},
                      {"cumulative_development_hours":1.3})
            with patch.object(runner,"load_inputs",return_value=inputs), \
                    patch.object(runner,"provenance",return_value=provenance), patch.object(runner,"context",side_effect=new_context):
                runner.run(args)
                runner.verify(args)
                result = json.loads((args.output_dir/"run.json").read_text())
                self.assertEqual((len(result["fits"]),len(result["pretraining"])),(24,12))
                self.assertEqual(result["status"],"complete")
                result["fits"][0]["outer_training"]["augmentation_policy"] = "noise"
                (args.output_dir/"run.json").write_text(json.dumps(result))
                with self.assertRaisesRegex(ValueError,"duration differ"):
                    runner.verify(args)


if __name__ == "__main__":
    unittest.main()
