import copy
import json
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import torch
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import test_phase2
from phase2_models import Network, Preprocessor, load_dataset, player_state, train_network
from run_phase2 import run_development as run_baselines, run_pilot as pilot_baselines
from run_phase3 import run_development as run_sequence, run_pilot as pilot_sequence
from run_phase4 import pretraining_data, run_development, run_pilot, setup
from summarize_phase4 import summarize


class Phase4Tests(unittest.TestCase):
    def setUp(self):
        self.fixture = test_phase2.Phase2Tests()
        self.fixture.setUp()

    def test_only_player_weights_transfer_and_all_branches_fine_tune(self):
        pre = Preprocessor().fit(self.fixture.training, self.fixture.training, 3, True)
        config = {"hidden_size": 8, "learning_rate": 0.001, "weight_decay": 0.01}
        for family in ("mlp", "gru"):
            torch.manual_seed(99)
            source = Network(25, 0, 8, family)
            state = player_state(source)
            # Zero learning rate exposes exact initialization after a real optimizer step.
            initialized, _ = train_network({**config, "learning_rate": 0.0}, pre, self.fixture.training,
                                           0, 1, 64, 100000, encoder=family, initial_player_state=state)
            torch.manual_seed(0)
            fresh = Network(25, 12, 8, family)
            for name, tensor in initialized.state_dict().items():
                torch.testing.assert_close(tensor, state[name] if name in state else fresh.state_dict()[name], rtol=0, atol=0)
            training = copy.deepcopy(self.fixture.training)
            training[0]["history"], training[0]["history_mask"] = [None] * 6, [False] * 6
            model, _ = train_network(config, pre, training, 0, 2, len(training), 100000, encoder=family,
                                     initial_player_state=state)
            for name in ("player_encoder", "destination_encoder", "fusion", "heads"):
                self.assertGreater(sum(float(p.grad.abs().sum()) for p in getattr(model, name).parameters()), 0)
            self.assertGreater(float(model.missing_history.grad.abs().sum()), 0)
            self.assertTrue(any(not torch.equal(t, player_state(model)[k]) for k, t in state.items()))
            with self.assertRaisesRegex(ValueError, "exactly the player"):
                train_network(config, pre, training, 0, 1, 64, 100000, encoder=family,
                              initial_player_state=source.state_dict())

    def prepare_fixture(self, root):
        manifest = self.fixture.fixture(root)
        _, rows = load_dataset(root)
        manifest["config"]["compute_budget"]["max_pretraining_epochs"] = 2
        for year in (2023, 2024):
            fold = manifest["folds"][str(year)]
            for prefix, boundary in (("", year), ("internal_", year - 1)):
                corpus = [rows[key] for key in fold["partitions"][prefix + "pretraining"]]
                for name, selected in (("train", [r for r in corpus if r["outcome_year"] < boundary - 1]),
                                       ("validation", [r for r in corpus if r["outcome_year"] == boundary - 1])):
                    key = prefix + "pretraining_duration_" + name
                    fold["partitions"][key] = [r["example_id"] for r in selected]
                    fold["counts"][key] = {"rows": len(selected)}
        (root / "manifest.json").write_text(json.dumps(manifest))
        return manifest, rows

    def test_nested_pretraining_boundaries_and_scaling(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest, rows = self.prepare_fixture(Path(directory))
            fold = manifest["folds"]["2023"]
            for internal in (False, True):
                train, val, refit, pre, _ = pretraining_data(rows, fold, 2023, internal)
                boundary = 2023 - int(internal)
                self.assertTrue(all(r["outcome_year"] < boundary - 1 for r in train))
                self.assertTrue(all(r["outcome_year"] == boundary - 1 for r in val))
                self.assertTrue(all(r["outcome_year"] < boundary for r in refit))
                self.assertEqual(pre.fit_player_ids, [r["example_id"] for r in train])
                before = pre.metadata()
                changed = copy.deepcopy(rows)
                for row in changed.values():
                    if row["outcome_year"] >= boundary - 1:
                        row["history"], row["targets"] = [1e10] * 6, [1e10] * 2
                self.assertEqual(pretraining_data(changed, fold, 2023, internal)[3].metadata(), before)
            bad = copy.deepcopy(fold)
            bad["partitions"]["internal_pretraining"].append(fold["partitions"]["heldout"][0])
            with self.assertRaisesRegex(ValueError, "Temporal boundary"):
                pretraining_data(rows, bad, 2023, True)
            bad = copy.deepcopy(fold)
            bad["partitions"]["pretraining_duration_train"].pop()
            with self.assertRaisesRegex(ValueError, "disjointly cover"):
                pretraining_data(rows, bad, 2023)

    def test_end_to_end_matrix_lineage_budget_and_corruption_guards(self):
        with tempfile.TemporaryDirectory() as directory, threadpool_limits(limits=1):
            root = Path(directory)
            self.prepare_fixture(root)
            args = Namespace(config=root / "config.json", dataset_dir=root, output_dir=root / "baseline_pilot")
            pilot_baselines(args)
            prior_pilot = args.output_dir / "pilot.json"
            args.pilot, args.output_dir = prior_pilot, root / "baseline"
            run_baselines(args)
            baseline_dir = args.output_dir
            config = json.loads((Path(__file__).resolve().parents[1] / "config/phase3.json").read_text())
            config.update(gru=config["gru"][:1], pilot_epochs=1, bootstrap_repetitions=10)
            (root / "phase3.json").write_text(json.dumps(config))
            args = Namespace(config=root / "phase3.json", dataset_dir=root, baseline_dir=baseline_dir,
                             prior_run=baseline_dir / "run.json", prior_pilot=prior_pilot, output_dir=root / "sequence_pilot")
            pilot_sequence(args)
            sequence_pilot = args.output_dir / "pilot.json"
            args.pilot, args.output_dir = sequence_pilot, root / "sequence"
            run_sequence(args)
            config = json.loads((Path(__file__).resolve().parents[1] / "config/phase4.json").read_text())
            config.update(mlp=config["mlp"][:1], gru=config["gru"][:1], pilot_epochs=1, bootstrap_repetitions=10)
            (root / "phase4.json").write_text(json.dumps(config))
            args = Namespace(config=root / "phase4.json", dataset_dir=root, baseline_dir=baseline_dir,
                             sequence_dir=root / "sequence", prior_run=root / "sequence/run.json",
                             prior_pilot=sequence_pilot, output_dir=root / "pilot")
            pilot = run_pilot(args)
            self.assertGreater(pilot["optimizer_step_ceiling"], 0)
            args.pilot, args.output_dir = args.output_dir / "pilot.json", root / "development"
            original = args.config.read_text()
            args.config.write_text(original + "\n")
            with self.assertRaisesRegex(ValueError, "Rerun the pilot"):
                run_development(args)
            self.assertFalse(args.output_dir.exists())
            args.config.write_text(original)
            result = run_development(args)
            self.assertEqual(len(result["pretraining"]), 24)
            self.assertEqual(len(result["fits"]), 24)
            self.assertEqual(len(result["selected"]), 4)
            self.assertEqual(len(result["comparisons"]), 8)
            self.assertEqual(len(result["matched_configuration_comparisons"]), 4)
            self.assertFalse(result["test_2025_evaluated"])
            self.assertGreater(result["cumulative_development_hours"], result["prior_development_hours"])
            report = summarize(args.output_dir, args.baseline_dir, args.sequence_dir, root)
            self.assertEqual(report["verified_pretraining_checkpoints"], 24)
            self.assertEqual(report["verified_transfer_checkpoints"], 24)
            for source in result["pretraining"]:
                self.assertEqual(source["duration"], source["selector_training"]["best_epoch"])
                self.assertLess(max(source["corpus"]["outcome_years"]), source["boundary_exclusive"])
            for fit in result["fits"]:
                self.assertEqual(fit["duration"], fit["inner_training"]["best_epoch"])
                self.assertEqual(fit["inner_preprocessing"]["fit_player_partition"], "internal_pretraining")
            with self.assertRaises(FileExistsError):
                run_development(args)
            args.output_dir = root / "guard"
            bad_config = {**config, "development_years": [2024, 2025]}
            args.config.write_text(json.dumps(bad_config))
            with self.assertRaisesRegex(ValueError, "frozen years"):
                setup(args)
            args.config.write_text(original)
            prior = json.loads(args.prior_run.read_text())
            prior["cumulative_development_hours"] = 12
            args.prior_run = root / "exhausted.json"
            args.prior_run.write_text(json.dumps(prior))
            with self.assertRaisesRegex(RuntimeError, "No development"):
                setup(args)
            checkpoint = Path(result["pretraining"][0]["checkpoint"])
            checkpoint.write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "Checkpoint hash mismatch"):
                summarize(root / "development", args.baseline_dir, args.sequence_dir, root)


if __name__ == "__main__":
    unittest.main()
