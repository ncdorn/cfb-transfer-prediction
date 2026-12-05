import argparse
import copy
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_rates_final as runner
import rate_models as models
from test_rate_dataset import flat_row


def fixture(n=8):
    rows = []
    for p in models.POSITIONS:
        for i in range(n):
            row = flat_row(f"transfer:2024:{p}{i}:School{i}", p, year=2024, rates=(i+1., 10.*(i+1)),
                           totals=(2.*(i+1), 20.*(i+1)), games=2, history_gp=5 if i % 2 else None)
            rows.append(row)
    return rows


def labels_and_inputs():
    rows = fixture()
    inputs, labels = [], []
    for row in rows:
        labels.append({k: row[k] for k in runner.LABEL_FIELDS | {"example_id"}} | {"verification_tier": "game_level"})
        inputs.append({**row, "targets": [None]*3, "target_mask": [False]*3,
                       "totals": [None]*2, "totals_mask": [False]*2, "outcome_label_reserved": True})
    return labels, inputs


class FinalTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)

    def test_seal_fails_before_loading_files(self):
        args = argparse.Namespace(command="refit", release_test_seal=False)
        with patch.object(runner, "load_inputs") as load:
            with self.assertRaisesRegex(ValueError, "release"):
                runner.run_fit(args)
            with self.assertRaisesRegex(ValueError, "release"):
                runner.evaluate(args)
            load.assert_not_called()

    def test_duration_rule_and_incomplete_evidence(self):
        self.assertEqual(runner.ceiling_mean([43,25,25,26]), 30)
        self.assertEqual(runner.ceiling_mean([94,74]), 84)
        for values in ([], [0], [2.5], [True]):
            with self.assertRaises(ValueError): runner.ceiling_mean(values)
        with self.assertRaises(ValueError): runner.duration_evidence({"pretraining": [], "fits": []}, {"fits": []})

    def test_reserved_overlay_is_exact_masked_and_preserves_accepted_fields(self):
        _, inputs = labels_and_inputs()
        original = []
        for i in range(592):
            row = copy.deepcopy(inputs[i % len(inputs)])
            row.update(example_id=f"transfer:2025:p{i}:School", outcome_year=2025, player_id=f"p{i}")
            original.append(row)
        overlay = copy.deepcopy(original)
        # A previously missing historical GP can be filled; previous observations cannot change.
        overlay[0]["history"][2] = 4
        overlay[0]["history_mask"][2] = True
        config = {"dataset_dir":"unused/base", "reserved_history_dir":"unused/overlay"}
        manifest = {"folds":{"2025":{"partitions":{"heldout":[r["example_id"] for r in original]}}}}
        with patch.object(runner,"read_rows",side_effect=[overlay, original]):
            self.assertEqual(len(runner.reserved_inputs(config,manifest)),592)
        for change in ({"position":"RB"}, {"targets":[1.,2.,2.], "target_mask":[True]*3},
                       {"history":[None]*15, "history_mask":[False]*15}):
            bad = copy.deepcopy(overlay)
            index = 1  # Row1 has previously accepted history.
            bad[index].update(change)
            with patch.object(runner,"read_rows",side_effect=[bad, original]):
                with self.assertRaises(ValueError): runner.reserved_inputs(config,manifest)

    def test_temporal_boundary_and_cohort(self):
        rows = fixture()
        by_id = {r["example_id"]: r for r in rows}
        fold = {"partitions": {"transfer_train": list(by_id), "pretraining": list(by_id)}}
        with self.assertRaisesRegex(ValueError, "Temporal"):
            runner.training_parts({"folds": {"2024": fold}}, by_id, 2024)
        with self.assertRaisesRegex(ValueError, "cohort"):
            runner.training_parts({"folds": {"2025": fold}}, by_id, 2025)
        with self.assertRaises(ValueError): runner.training_parts({}, {}, 2026)

    def test_outcome_join_preserves_features_unknown_and_zero(self):
        labels, inputs = labels_and_inputs()
        labels[0].update(targets=[None]*3, target_mask=[False]*3)
        labels[1].update(targets=[None,None,0], target_mask=[False,False,True], totals=[0.,0.])
        original = copy.deepcopy(inputs)
        joined = runner.join_outcomes(inputs, labels)
        self.assertEqual(inputs, original)
        self.assertEqual(joined[0]["target_mask"], [False]*3)
        self.assertEqual(joined[1]["targets"], [None,None,0])
        self.assertEqual(joined[0]["history"], inputs[0]["history"])
        for bad in (labels[:-1], labels + labels[:1]):
            with self.assertRaises(ValueError): runner.join_outcomes(inputs, bad)

    def test_invalid_outcome_payloads_fail(self):
        for change in ({"history": [0]*15}, {"targets": [2.,10.,2]}, {"targets": [1.,10.,None], "target_mask": [True,True,False]},
                       {"verification_tier": "statcrew_game_level"}, {"targets": [None,None,0], "target_mask": [False,False,True]}):
            labels, inputs = labels_and_inputs()
            labels[0].update(change)
            with self.assertRaises(ValueError): runner.join_outcomes(inputs, labels)

    def test_predictions_require_exact_models_seeds_and_ids(self):
        rows = fixture()
        records = [r for name, seeds in runner.MODELS.items() for seed in seeds
                   for r in runner.prediction_records(name, seed, rows, np.ones((len(rows),2)), np.ones(len(rows)))]
        self.assertEqual(set(runner.aligned_predictions(records, rows)), set(runner.MODELS))
        for bad in (records[:-1], records + records[:1], records + [{**records[0], "seed": 9}]):
            with self.assertRaises(ValueError): runner.aligned_predictions(bad, rows)
        with self.assertRaises(ValueError): runner.prediction_records("primary",0,rows,np.ones((len(rows),2)),np.full(len(rows),np.nan))

    def test_seed_error_aggregation_and_sparse_sensitivity(self):
        rows = fixture(30)
        for row in rows:
            if row["position"] in ("WR", "TE"):
                row["history"][2] = None
                row["history_mask"][2] = False
        truth = np.array([r["targets"][:2] for r in rows])
        records = []
        for name, seeds in runner.MODELS.items():
            for seed in seeds:
                pred = truth.copy()
                pred[:,1] += [-2.,0.,2.][seed] if name == "primary" else 0
                records += runner.prediction_records(name,seed,rows,pred,np.full(len(rows),2.))
        scales = {v:models.evaluation_scales(rows,variant=v).tolist() for v in ("all_accepted","excluding_numerator_disagreement")}
        result = runner.report(rows,records,scales,repetitions=100)
        self.assertGreater(result["models"]["primary"]["mean_seed_score"],0)
        self.assertEqual(result["models"]["secondary"]["mean_seed_score"],0)
        self.assertIsNone(result["models"]["primary"]["sensitivity"]["all_three_history_gp"]["score"])
        self.assertEqual(sum(v[p]["rows"] for v in result["history_gp_depth"].values() for p in models.POSITIONS),len(rows))
        self.assertGreater(result["paired_primary_minus_secondary"]["athlete"]["difference"],0)

    def test_fixed_fits_and_checkpoint_reload(self):
        rows = fixture()
        config = runner.read_json(ROOT / runner.CONFIG)
        config = copy.deepcopy(config)
        config["durations"] = {"pretraining":dict.fromkeys(("0","1","2"),1),
                               "fine_tuning":dict.fromkeys(("0","1","2"),1),"tree_iterations":{"0":2},
                               **({"destination_pretraining":dict.fromkeys(("0","1","2"),1),
                                   "destination_fine_tuning":dict.fromkeys(("0","1","2"),1),
                                   "destination_tree_iterations":{"0":2}} if "gru_destination" in runner.MODELS else {})}
        original = copy.deepcopy(rows)
        with tempfile.TemporaryDirectory() as tmp:
            fits, transforms = runner.fit_bundle(config,rows,rows,Path(tmp),time.perf_counter()+60)
            run = {"fits":fits,"transforms":transforms}
            run = json.loads(json.dumps({**run, "scales": {v:models.evaluation_scales(rows,variant=v).tolist()
                                      for v in ("all_accepted","excluding_numerator_disagreement")},
                    "training": {"transfer":runner.rates.corpus_summary(rows,rows),
                                 "same_school":runner.rates.corpus_summary(rows,rows)}}))
            runner.verify_training_metadata(config,run,rows,rows,rows)
            tampered = copy.deepcopy(run)
            tampered["scales"]["all_accepted"][0][0] *= 2
            with self.assertRaises(ValueError): runner.verify_training_metadata(config,tampered,rows,rows,rows)
            tampered = copy.deepcopy(config)
            tampered["durations"]["fine_tuning"]["0"] = 2
            with self.assertRaises(ValueError): runner.verify_training_metadata(tampered,run,rows,rows,rows)
            first = runner.bundle_predictions(config,run,rows,rows)
            self.assertEqual(first,runner.bundle_predictions(config,run,rows,rows))
            self.assertEqual(len(first),len(rows)*sum(len(seeds) for seeds in runner.MODELS.values()))
            self.assertEqual([f['training']['epochs'] for f in fits if f['model']=='primary'],[1]*3)
            run["fits"][0]["sha256"] = "wrong"
            with self.assertRaises(ValueError): runner.bundle_predictions(config,run,rows,rows)
        self.assertEqual(rows,original)

    def test_scoring_requires_audit_and_is_once_only(self):
        labels, inputs = labels_and_inputs()
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            config_path = directory/"config.json"
            runner.write_json(config_path,{"frozen":"synthetic"})
            acceptance_hash = runner.digest(ROOT/"config/participation_acceptance.json")
            label_path = directory/"labels.jsonl"
            label_path.write_text("".join(json.dumps(r)+"\n" for r in labels))
            evidence = directory/"evidence.json"
            runner.write_json(evidence,{"synthetic_audit":True})
            run = {"phase":"refit","status":"complete","year":2025,"checkpoint_reload_verified":True,
                   "test_2025_predictions_generated":True,"test_2025_evaluated":False,"cumulative_final_hours":0.1,
                   "scales":{v:models.evaluation_scales(fixture(),variant=v).tolist()
                             for v in ("all_accepted","excluding_numerator_disagreement")}}
            runner.write_json(directory/"run.json",run)
            (directory/"predictions.jsonl").write_text("synthetic sealed predictions")
            runner.write_json(directory/"prediction_seal.json",{"config_sha256":runner.digest(config_path),
                "run_sha256":runner.digest(directory/"run.json"),"predictions_sha256":runner.digest(directory/"predictions.jsonl"),
                "outcomes_joined":False,"candidates":592})
            audit_path = directory/"audit.json"
            audit = {"protocol_sha256":runner.digest(config_path),"acceptance_sha256":acceptance_hash,
                     "gates":{"audited":False},"waivers":[],"outcomes_used_for_model_selection":False,
                     "evidence_sha256":{str(evidence):runner.digest(evidence)},
                     "labels_path":str(label_path),"labels_sha256":runner.digest(label_path)}
            runner.write_json(audit_path,audit)
            config = {"required_outcome_gates":["audited"]}
            args = argparse.Namespace(release_test_seal=True,config=config_path,output_dir=directory,outcome_audit=audit_path)
            with patch.object(runner,"load_inputs",return_value=(config,{},{})), \
                 patch.object(runner,"reserved_inputs",return_value=inputs), \
                 patch.object(runner,"read_rows_predictions",return_value=[]), \
                 patch.object(runner,"report",return_value={"synthetic":True}):
                with self.assertRaisesRegex(ValueError,"audit gates"):
                    runner.evaluate(args)
                self.assertFalse((directory/"evaluation_started.json").exists())
                audit["gates"]["audited"] = True
                audit_path.write_text(json.dumps(audit))
                self.assertEqual(runner.evaluate(args)["status"],"complete")
                self.assertTrue(runner.read_json(directory/"evaluation_ledger.json")["test_2025_evaluated"])
                with self.assertRaises(FileExistsError): runner.evaluate(args)

    def test_writes_are_exclusive(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"evaluation_started.json"
            runner.write_json(path,{"attempt":1})
            with self.assertRaises(FileExistsError): runner.write_json(path,{"attempt":2})


if __name__ == "__main__":
    unittest.main()
