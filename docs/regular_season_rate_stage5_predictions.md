# Stage 5: final refit and sealed 2025 predictions

**Subsequent Stage 6:** the user later authorized the [independent outcome audit and one-time evaluation](regular_season_rate_stage6_evaluation.md), now complete. This page preserves the prediction-time record; the models, predictions, run and seal are unchanged.

Completed December 2, 2026 following the user's explicit instruction to retrain the five frozen models and save 2025 predictions while keeping outcome labels and test performance sealed. The [R5 v2 contract](regular_season_rate_final_evaluation_v2.md), config and runner are unchanged. There was one final fit attempt, with no tuning or retries. Stage 6 has not run.

**2025 outcome labels were not collected, opened or joined. No test score, residual, ranking by test error or other test performance was calculated.** The release flag used below authorizes this runner's refit/input-inference action only under the recorded user instruction; it does not authorize outcome collection or evaluation.

## Models and training

| Saved variant | Role | Seeds | Prediction records |
| --- | --- | --- | ---: |
| `primary` | Player-only pretrained GRU c8 | 0/1/2 | 1,776 |
| `secondary` | Player-only boosted tree c2 | 0 | 592 |
| `gru_destination` | Destination-context pretrained GRU c7 | 0/1/2 | 1,776 |
| `tree_destination` | Destination-context boosted tree c1 | 0 | 592 |
| `persistence` | Most recent observed historical rates/GP, otherwise frozen training-position median rule | 0 | 592 |

All five variants cover the exact same **592 candidate IDs**: **5,328 prediction records** in total. The GRU seed predictions stay separate. Each record contains only example ID, model, seed, predicted count/game and yards/game, and auxiliary predicted GP. These are **regular-season rates**, not full-season totals; rate×12 is only a display pace.

The fresh refit used the frozen 2025-fold training partitions: 1,207 eligible transfers from 2021–2024, including **894 complete rate pairs and 897 GP-supervised rows**, and 17,860 same-school examples from 2014–2024, including **12,774 supervised rate pairs**. Neural training uses accepted GP rows and masks; verified GP=0 leaves rates undefined. No training outcome is from 2025. All transformations and evaluation scales were fitted within these training boundaries.

Both GRU variants use seeds 0/1/2, their frozen pretraining and fine-tuning recipes, fresh heads/optimizers and fixed durations. Player-only GRU: pretrain 30/24/44 and fine-tune 66/84/88 epochs. Destination GRU: base-c1 pretrain 12/11/19 and fine-tune 24/26/26. Trees use fixed 42/56 iterations. Persistence has no optimized parameters; its medians come from transfer training. The output contains **14 checkpoint files**: six pretrained encoders, six fine-tuned GRUs and two tree bundles.

The 2025 input rows come from the hash-verified redacted `reserved-history-v3` artifact. Every outcome is masked, all original non-history fields match, and prior accepted history values are preserved. Lagged destination inputs are 2024 team statistics; destination moments use transfer training only.

## Verification and seal

Before saving the seal, the frozen runner recomputed training metadata and independently reloaded checkpoints twice, reproducing all predictions exactly. Its exact-ID/model/seed validation passed. A separate structural audit recomputed the permitted training transforms, scales, durations, settings and corpus metadata; verified every checkpoint hash; and checked the saved prediction file's coverage, finiteness, shapes, bounds and hashes. It performed no outcome join or error calculation.

Local artifacts, under `outputs/regular_season_rates/finalization/stage5_2026_12_02/`:

- `authorization.json`: explicit prediction-only authorization, scope and frozen contract hash; binds the latest v2 development rehearsal even though the unchanged runner retains its frozen v1 predecessor link.
- `refit/run.json`: complete final fit, settings/moments, training metadata, checkpoint hashes, training curves and compute ledger.
- `refit/predictions.jsonl`: all 5,328 model/seed forecasts, no outcome values.
- `refit/prediction_seal.json`: binds config, run, predictions and candidate count, with `outcomes_joined=false`.
- `verify_predictions.py` and `verification.json`: separate input/checkpoint/prediction structural-audit source and evidence.

The run explicitly records `test_2025_predictions_generated=true`, `checkpoint_reload_verified=true`, `test_2025_evaluated=false`; the independent audit records `test_2025_outcomes_accessed=false`. There is no evaluation-start marker, evaluation ledger, development report or test report in this final output directory. Keep the run, checkpoints, predictions and seal unchanged.

| Artifact | SHA256 |
| --- | --- |
| Frozen v2 config | `2c0552988de217708ccb731d02d6d6771ade707c15921b29ad78e4dc0eb69a46` |
| Final run | `76260a607f69711147299cd3b5d2f6da05bb9dadf86873763de7ff2329305795` |
| Predictions | `d253a87c249bb9479c9f85479774789e4c64709164c0adfa01372109ceba56cf` |
| Prediction seal | `6fd604081423d1a092564452f7e3a214981565bcb08f5e2c59932f1966d0b153` |

Final refitting, reloads and prediction took **0.006612 device-hours (23.80 seconds)** of the shared 3h final budget. The separate structural audit took 1.22 seconds of non-training bookkeeping. Development compute remains 1.383818h. No code/config/dependency changes were needed; the unchanged v2 path had passed 92 rate tests in Stage 4. Actual final checkpoint reloads, training-metadata recomputation and saved-artifact validation are the Stage 5 checks; no test-performance tests were run.

Required independent review passed with no actionable findings. Its local record is `outputs/regular_season_rates/finalization/stage5_2026_12_02/review.json`; the reviewer verified coverage, hashes, checkpoints, frozen training boundaries/settings and documentation without opening outcomes or computing test performance.

## Executed command and handoff

From the repository root, using the complete `uv.lock` environment:

```sh
LOKY_MAX_CPU_COUNT=1 /private/tmp/cfb-stage3-venv/bin/python scripts/run_rates_final_v2.py check
LOKY_MAX_CPU_COUNT=1 /private/tmp/cfb-stage3-venv/bin/python scripts/run_rates_final_v2.py refit \
  --release-test-seal \
  --output-dir outputs/regular_season_rates/finalization/stage5_2026_12_02/refit
LOKY_MAX_CPU_COUNT=1 /private/tmp/cfb-stage3-venv/bin/python \
  outputs/regular_season_rates/finalization/stage5_2026_12_02/verify_predictions.py
```

These are executed commands, not instructions to repeat the fit. The output and verification files are exclusive and already exist. Source/checkpoint hashes remain bound to the original frozen config. No forecast-driven changes are permitted after this handoff.

The next stage requires separate authorization to collect/use outcome labels, publication of the independent 2025 audit under the frozen v2 protocol, and verification of this existing prediction seal. Until then keep outcomes and all test performance sealed. Future audit/source changes cannot alter these predictions or extend historical label waivers. Score the frozen five-model lineup once, after that independent gate passes.
