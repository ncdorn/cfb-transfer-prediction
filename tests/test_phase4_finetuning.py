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

import test_phase4
from diagnose_phase4_finetuning import run, setup, verify_run
from phase2_models import Network, digest, is_player_parameter, network_optimizer
from run_phase2 import run_development as run_baselines, run_pilot as pilot_baselines
from run_phase3 import run_development as run_sequence, run_pilot as pilot_sequence
from run_phase4 import run_development as run_pretraining, run_pilot as pilot_pretraining
from summarize_phase4 import summarize


class FineTuningTests(unittest.TestCase):
    def setUp(self):
        self.fixture = test_phase4.Phase4Tests()
        self.fixture.setUp()

    def test_optimizer_preserves_default_and_splits_all_player_parameters(self):
        settings = {"hidden_size": 8, "learning_rate": 0.001, "weight_decay": 0.01}
        for family in ("mlp", "gru"):
            model = Network(25, 12, 8, family)
            control = copy.deepcopy(model)
            optimizer = network_optimizer(model, settings)
            original = torch.optim.AdamW(control.parameters(), lr=0.001, weight_decay=0.01)
            for network in (model, control):
                for parameter in network.parameters():
                    parameter.grad = torch.ones_like(parameter)
            optimizer.step()
            original.step()
            for actual, expected in zip(model.parameters(), control.parameters()):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            slow = network_optimizer(model, {**settings, "encoder_learning_rate_multiplier": 0.1})
            self.assertEqual([g["lr"] for g in slow.param_groups], [0.0001, 0.001])
            all_ids = [id(p) for g in slow.param_groups for p in g["params"]]
            self.assertEqual(len(all_ids), len(set(all_ids)))
            self.assertEqual(set(all_ids), {id(p) for p in model.parameters()})
            self.assertEqual({id(p) for p in slow.param_groups[0]["params"]},
                             {id(p) for name, p in model.named_parameters() if is_player_parameter(name)})
            self.assertTrue(all(p.requires_grad for p in model.parameters()))
            regularized = network_optimizer(model, {**settings, "encoder_learning_rate_multiplier": 0.1, "weight_decay": 0.1})
            self.assertEqual([g["weight_decay"] for g in regularized.param_groups], [0.1, 0.1])
            for invalid in (0, -1, 2, True, float("nan"), float("inf")):
                with self.assertRaisesRegex(ValueError, "multiplier"):
                    network_optimizer(model, {**settings, "encoder_learning_rate_multiplier": invalid})

    def prepare_runs(self, root):
        self.fixture.prepare_fixture(root)
        args = Namespace(config=root / "config.json", dataset_dir=root, output_dir=root / "baseline_pilot")
        pilot_baselines(args)
        prior_pilot = args.output_dir / "pilot.json"
        args.pilot, args.output_dir = prior_pilot, root / "baseline"
        run_baselines(args)
        repo = Path(__file__).resolve().parents[1]
        config = json.loads((repo / "config/phase3.json").read_text())
        config.update(gru=config["gru"][:1], pilot_epochs=1, bootstrap_repetitions=10)
        (root / "phase3.json").write_text(json.dumps(config))
        args = Namespace(config=root / "phase3.json", dataset_dir=root, baseline_dir=root / "baseline",
                         prior_run=root / "baseline/run.json", prior_pilot=prior_pilot, output_dir=root / "sequence_pilot")
        pilot_sequence(args)
        sequence_pilot = args.output_dir / "pilot.json"
        args.pilot, args.output_dir = sequence_pilot, root / "sequence"
        run_sequence(args)
        config = json.loads((repo / "config/phase4.json").read_text())
        config.update(mlp=config["mlp"][:1], gru=config["gru"][:1], pilot_epochs=1, bootstrap_repetitions=10)
        (root / "phase4.json").write_text(json.dumps(config))
        args = Namespace(config=root / "phase4.json", dataset_dir=root, baseline_dir=root / "baseline",
                         sequence_dir=root / "sequence", prior_run=root / "sequence/run.json",
                         prior_pilot=sequence_pilot, output_dir=root / "pretraining_pilot")
        pilot_pretraining(args)
        args.pilot, args.output_dir = args.output_dir / "pilot.json", root / "pretraining"
        run_pretraining(args)
        summarize(args.output_dir, args.baseline_dir, args.sequence_dir, root)
        config = json.loads((repo / "config/phase4_finetuning_diagnostic.json").read_text())
        config.update(epochs=2, pilot_epochs=1, bootstrap_repetitions=10, revised_configuration_cap_per_variant=4)
        (root / "finetuning.json").write_text(json.dumps(config))
        return Namespace(config=root / "finetuning.json", dataset_dir=root, baseline_dir=root / "baseline",
                         sequence_dir=root / "sequence", pretraining_dir=root / "pretraining",
                         prior_run=root / "pretraining/run.json", output_dir=root / "diagnostic")

    def test_complete_diagnostic_preserves_sources_and_reloads_every_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory, threadpool_limits(limits=1):
            root = Path(directory)
            args = self.prepare_runs(root)
            paths = [args.baseline_dir / "run.json", args.sequence_dir / "run.json",
                     args.pretraining_dir / "run.json", args.pretraining_dir / "predictions.jsonl",
                     args.pretraining_dir / "verification.json"]
            before = {path: digest(path) for path in paths}
            result = run(args)
            self.assertEqual(len(result["fits"]), 48)
            self.assertEqual(len(result["selected"]), 8)
            self.assertEqual(len(result["comparisons"]), 12)
            self.assertEqual(len(result["matched_configuration_comparisons"]), 8)
            self.assertEqual(verify_run(args)["verified_transfer_checkpoints"], 48)
            self.assertEqual({path: digest(path) for path in paths}, before)
            self.assertFalse(result["test_2025_evaluated"])
            self.assertGreater(result["cumulative_development_hours"], result["prior_development_hours"])
            self.assertEqual(result["budget_revision"]["revised_cap"], 4)
            for fit in result["fits"]:
                self.assertEqual(fit["duration"], fit["inner_training"]["best_epoch"])
                self.assertEqual(fit["outer_training"]["optimizer_learning_rates"], {"player": 0.0001, "transfer": 0.001})
                if fit["initialization"] == "scratch":
                    self.assertEqual(fit["pretraining_lineage"], {"inner": None, "outer": None})
                else:
                    self.assertNotEqual(fit["pretraining_lineage"]["inner"], fit["pretraining_lineage"]["outer"])
            control_hashes = {path: digest(path) for path in
                              (args.output_dir / "run.json", args.output_dir / "verification.json", args.output_dir / "predictions.jsonl")}
            regularization = {**json.loads(args.config.read_text()), "transfer_weight_decay": 0.1,
                              "revised_configuration_cap_per_variant": 5}
            regularization_path = root / "regularization.json"
            regularization_path.write_text(json.dumps(regularization))
            regularization_args = Namespace(**{**vars(args), "config": regularization_path,
                                               "control_dir": args.output_dir, "prior_run": args.output_dir / "run.json",
                                               "output_dir": root / "regularization"})
            regularized = run(regularization_args)
            self.assertEqual(verify_run(regularization_args)["verified_transfer_checkpoints"], 48)
            self.assertEqual(regularized["budget_revision"]["prior_cap"], 4)
            self.assertEqual(regularized["budget_revision"]["revised_cap"], 5)
            self.assertTrue(all(f["settings"]["weight_decay"] == 0.1 for f in regularized["fits"]))
            self.assertEqual({path: digest(path) for path in paths}, before)
            self.assertEqual({path: digest(path) for path in control_hashes}, control_hashes)
            with self.assertRaises(FileExistsError):
                run(args)
            args.output_dir = root / "guard"
            original = args.config.read_text()
            bad = {**json.loads(original), "development_years": [2024, 2025]}
            args.config.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, "frozen years"):
                setup(args)
            args.config.write_text(original)
            prior = json.loads(args.prior_run.read_text())
            prior["cumulative_development_hours"] = 12
            args.prior_run = root / "exhausted.json"
            args.prior_run.write_text(json.dumps(prior))
            with self.assertRaisesRegex(RuntimeError, "No development"):
                setup(args)
            args.output_dir = root / "diagnostic"
            Path(result["fits"][0]["checkpoint"]).write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "Checkpoint hash mismatch"):
                verify_run(args)


if __name__ == "__main__":
    unittest.main()
