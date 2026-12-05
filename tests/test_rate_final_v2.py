"""Reuse final-protocol safety checks and test destination-specific recipes/features."""
import copy
import json
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import test_rate_final as original
import run_rates_final_v2 as runner


class DestinationFinalTests(original.FinalTests):
    def setUp(self):
        super().setUp()
        self.runner_patch = patch.object(original, "runner", runner)
        self.runner_patch.start()
        self.addCleanup(self.runner_patch.stop)

    def test_destination_moments_use_only_transfer_training_and_features_change(self):
        transfer = original.fixture()
        corpus = copy.deepcopy(transfer)
        for row in corpus:
            row["destination"] = [10000.]*6
        transforms = runner.training_transforms(transfer,corpus)
        for name in runner.RECIPES:
            pre, _ = transforms[name]
            self.assertEqual(pre.context, name.endswith("destination"))
            self.assertEqual(pre.fit_destination_count,len(transfer) if pre.context else 0)
            if pre.context:
                self.assertTrue(np.array_equal(pre.destination_mean,np.ones(6)))
        changed = copy.deepcopy(transfer)
        changed[0]["destination"][0] += 2
        for name in runner.RECIPES:
            pre,_ = transforms[name]
            same = np.array_equal(pre.tabular(transfer),pre.tabular(changed))
            self.assertEqual(same,not pre.context)

    def test_destination_duration_evidence_and_encoder_lineage(self):
        config = runner.read_json(original.ROOT/runner.CONFIG)
        r3 = runner.read_json(original.ROOT/config['development_run'])
        tune = runner.read_json(original.ROOT/config['tuning_run'])
        self.assertEqual(runner.duration_evidence(r3,tune),config['durations'])
        indexed = {r['checkpoint_sha256']:r for r in r3['pretraining']}
        for fit in config['checkpoint_lineage']['destination_fine_tuning']:
            encoder = indexed[fit['pretraining_checkpoint_sha256']]
            self.assertEqual(encoder['configuration_index'],1)
            self.assertEqual(encoder['year'],fit['year'])
            self.assertEqual(encoder['seed'],fit['seed'])
        broken = copy.deepcopy(tune)
        broken['fits'] = [r for r in broken['fits'] if not(r['variant']=='gru_pretrained_h3_destination'
                                                          and r['configuration_index']==7 and r['seed']==0 and r['year']==2023)]
        with self.assertRaises(ValueError):runner.duration_evidence(r3,broken)

    def test_destination_fixed_fits_and_metadata_reject_wrong_recipe(self):
        transfer = original.fixture()
        corpus = copy.deepcopy(transfer)
        config = copy.deepcopy(runner.read_json(original.ROOT/runner.CONFIG))
        for durations in config['durations'].values():
            for seed in durations: durations[seed]=1
        with tempfile.TemporaryDirectory() as tmp:
            fits, transforms = runner.fit_bundle(config,transfer,corpus,Path(tmp),time.perf_counter()+60)
            run = json.loads(json.dumps({'fits':fits,'transforms':transforms,
                'scales':{v:runner.models.evaluation_scales(transfer,variant=v).tolist() for v in runner.rates.VARIANTS},
                'training':{'transfer':runner.rates.corpus_summary(transfer,transfer),'same_school':runner.rates.corpus_summary(corpus,transfer)}}))
            runner.verify_training_metadata(config,run,transfer,corpus,transfer)
            self.assertEqual(len(fits),8)
            for fit in fits:
                if fit['model']=='gru_destination':
                    saved = torch.load(fit['checkpoint'],weights_only=True)
                    encoder = torch.load(fit['pretraining_checkpoint'],weights_only=True)
                    self.assertTrue(saved['preprocessing']['context'])
                    self.assertFalse(encoder['preprocessing']['context'])
                    self.assertEqual(saved['settings']['learning_rate'],.001)
                    self.assertEqual(encoder['settings']['weight_decay'],.01)
            bad = copy.deepcopy(config)
            bad['destination_fine_tuning_settings']['learning_rate']=.0003
            with self.assertRaises(ValueError):runner.verify_training_metadata(bad,run,transfer,corpus,transfer)
