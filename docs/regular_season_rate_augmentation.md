# Stage 3: fixed GRU augmentation experiment

Frozen and run December 2, 2026. **Complete and verified; no augmentation is adopted. The tuned c8 GRU remains primary and the boosted tree remains secondary.** The config SHA-256 is `3f9a296f9db8bd555eb5fb0b9dfe6df669f587e05e88106673e3927c99e9a77c`, frozen before the first real-data pilot fit after implementation review and tests. This is the final bounded development round in the [finalization plan](regular_season_rate_finalization.md), using the original rates-v2 development data. The [Stage 2 history artifact](reserved_player_history_audit.md) was not loaded by this experiment. All 2025 outcomes and test performance remain sealed. Stage 4 is next; do not reopen tuning based on these results.

The user chose additional augmented views of the existing audited same-school examples for the expanded-pretraining arm. No new real player labels or independent athletes are added. This follows multiple prior uses of the same development folds and is exploratory selection, not a pre-registered test.

## Frozen scope

The [contract](../config/regular_season_rates_augmentation.json) pins source runs, predictions, verification records, dataset manifest, original budget and lockfile. Four arms are run at one fixed setting each:

| Arm | Transfer fine-tuning | Same-school encoder |
| --- | --- | --- |
| Reference | Unchanged adopted c8 | Original base-c2 encoder |
| History truncation | Each training forward pass truncates 25% of histories to the most recent one or two calendar slots, equally likely | Original base-c2 encoder |
| Input noise | Independent mean-one lognormal multiplier per training history slot, log standard deviation 0.05 | Original base-c2 encoder |
| Expanded pretraining | Unchanged adopted c8 | Refit on twice the exposures per epoch; half of examples are stochastically augmented with the same truncation and noise rules |

Fine-tuning is fixed at width 48, learning rate 0.0003, encoder LR multiplier 0.1 and weight decay 0.1. The pretraining recipe is the adopted model's **base c2**, width 48, LR 0.0003 and weight decay 0.01, without the transfer LR multiplier. The other three arms reuse the exact hash-verified encoder checkpoints for that base/year/stage/seed. Every reference prediction and transfer duration must equal the adopted c8 result exactly or the run fails.

Truncation masks/zeros only removed historical statistics, retaining calendar slots, roster flags and offsets; the most recent slot is retained. Noise multiplies observed count, yards and both derived rates by the same slot factor, retaining GP and masks. Missing statistics are never filled, targets are never perturbed, and validation inputs are unchanged. Augmentation runs inside the network's training forward pass; evaluation uses the unchanged base network and identical state keys.

The expanded arm uses the same unique audited corpus, with two exposures/example/epoch and independent 50% clean/augmented selection. This changes augmentation **and compute/exposure**, so it does not isolate an increase in independent data or a compute-matched pretraining benefit. Transfer fine-tuning remains clean. Transformations are fitted to original permitted training rows, not augmented data. Every pretraining duration selector/refit uses its own chronological corpus and the original rate-only selection rules.

All arms use the frozen 2023/2024 forward folds, seeds 0/1/2, masks, loss weights (0.5/0.5/0.1), epoch/patience ceilings and training-only evaluation scales. The runner calls the historical training functions without changing their files. Networks and hyperparameters are not searched again.

## Selection and accounting

Report each arm's equal-year S (mean seed errors, not an ensemble), individual development years/seeds, raw count/game and yards/game MAE/RMSE, GP secondary MAE, numerator-disagreement sensitivity, selected durations, unique corpus size and effective training exposures.

An arm is eligible only if its point difference versus reference is negative in **both 2023 and 2024**, and both athlete- and destination-grouped paired 95% intervals lie strictly below zero (1,000 draws, seed 0, existing equal-year/position rules and valid-draw threshold). Pick the lowest S among eligible arms, with declared arm order resolving exact ties. Otherwise keep the reference. No additional settings, combinations or reruns selected from errors are allowed. The primary model remains the pretrained player-only GRU; the boosted-tree secondary is not retuned.

There are four arm/model combinations this round, three new and one reference refit. The earlier GRU search had 12 distinct settings per variant (including the original three); the tree had three. Report this added augmentation/exposure search separately rather than claiming equal search budgets or adding repeated seeds as independent candidates. Intervals condition on the reused development rows/configurations and exclude sequential-selection uncertainty.

## Implementation and verification

[`rate_history_augmentation.py`](../scripts/rate_history_augmentation.py) supplies training-only feature transforms and a network with the base state keys. [`run_rates_augmentation.py`](../scripts/run_rates_augmentation.py) provides `pilot`, `run` and `verify`; the standard rate loader drops reserved outcomes before model code, and an additional guard rejects a 2025 row.

The verifier reloads all 24 transfer checkpoints and 12 new pretraining checkpoints, checks original/expanded encoder lineage and chronological corpus hashes, selector/refit exposure counts, both transfer-policy logs, durations and train-fitted transforms, then reproduces predictions, scores, grouped intervals and selection. The reference is rechecked against the original c8 predictions. Historical source scripts/checkpoints/results are preserved.

The project environment had stalled cloud-backed dependency imports. A fresh temporary environment was installed from the unchanged lockfile with `UV_PROJECT_ENVIRONMENT=/private/tmp/cfb-stage3-venv` and `UV_CACHE_DIR=/private/tmp/cfb-stage3-uv-cache`. It uses Python 3.12.5, NumPy 2.5.4, Torch 2.14.1 and scikit-learn 1.9.1; training is CPU-only with one thread and deterministic algorithms.

Before real-data fits, 35 relevant tests passed (nine augmentation/pipeline, six historical GRU-tuning, 20 rate-dataset). They cover deterministic augmentation, mask/calendar/rate consistency, exact clean-network evaluation, reference training parity, pilot failure accounting/deadline, sealed-outcome rejection and a synthetic end-to-end run/reload with tamper rejection. The inherited prediction reader emits an unclosed-file resource warning in synthetic verification; its frozen file is left unchanged. A future non-historical reader can close streams explicitly. Reusing the existing trainer also avoids another copied training loop.

## Reproduce

Run from the repository root in the locked environment; use new output directories for repeats. The config must be frozen before the pilot. The pilot records timings only and computes a two-times-margin ceiling before development fitting:

```sh
LOKY_MAX_CPU_COUNT=1 /private/tmp/cfb-stage3-venv/bin/python scripts/run_rates_augmentation.py pilot \
  --output-dir outputs/regular_season_rates/rates_v2/augmentation/pilot
LOKY_MAX_CPU_COUNT=1 /private/tmp/cfb-stage3-venv/bin/python scripts/run_rates_augmentation.py run \
  --pilot outputs/regular_season_rates/rates_v2/augmentation/pilot/pilot.json \
  --output-dir outputs/regular_season_rates/rates_v2/augmentation/development
LOKY_MAX_CPU_COUNT=1 /private/tmp/cfb-stage3-venv/bin/python scripts/run_rates_augmentation.py verify \
  --output-dir outputs/regular_season_rates/rates_v2/augmentation/development
```

Compute chains from the tuned shuffled diagnostic (1.318339 development hours); pilot accounting starts from rates-v2 R3's 0.002998 cumulative pilot hours. The pilot's two-times-margin development ceiling was **0.355 CPU hours**, within the available 10.682 hours. The run used **0.054879 CPU hours**, bringing cumulative development use to **1.373219 of 12 hours**. Cumulative pilot use is **0.003490 of 0.5 hours**. The final three-hour allowance is untouched. Failed/repeated pilots carry their previous `pilot.json` with `--prior-pilot`; failed development runs carry `--prior-failed-run`. Every attempt records hours and status; training has shared deadlines. This run and pilot completed without a failed real-data fit attempt.

## Results

The six reference fits reproduced all **2,403 historical c8 prediction records** and their transfer durations exactly. Every arm predicts the same full held-out cohorts (342/459 examples); primary rate scoring uses the same **275/348 complete pairs** and training-only scales. Lower S is better.

| Arm | 2023 | 2024 | S | Difference vs reference | Adopted |
| --- | ---: | ---: | ---: | ---: | --- |
| Reference | 0.7179 | 0.6776 | **0.6978** | — | retained |
| History truncation | 0.7176 | 0.6824 | 0.7000 | +0.0022 | no |
| Input noise | 0.7198 | 0.6779 | 0.6988 | +0.0011 | no |
| Expanded augmented pretraining | 0.7215 | 0.6817 | 0.7016 | +0.0038 | no |

Paired intervals are arm minus reference; positive favors the reference. All 1,000 draws are valid for both groupings in each comparison.

| Arm | 2023 / 2024 difference | Athlete 95% | Destination 95% |
| --- | --- | --- | --- |
| History truncation | −0.0004 / +0.0047 | [−0.0006, +0.0050] | [−0.0001, +0.0044] |
| Input noise | +0.0019 / +0.0003 | [+0.0003, +0.0018] | [+0.0002, +0.0018] |
| Expanded augmented pretraining | +0.0035 / +0.0041 | [+0.0015, +0.0059] | [+0.0015, +0.0060] |

Truncation's small 2023 gain does not hold in 2024, and its mean interval includes zero. Noise and expanded augmented pretraining worsen both years; both grouped conditional intervals exclude zero in the worse direction. None satisfies the fixed adoption rule. This is a negative result for these exact settings, not evidence that every possible augmentation is harmful. No further setting/combination was tried after seeing the errors.

Fine-tuning epochs by seed 0/1/2:

| Arm | 2023 | 2024 |
| --- | --- | --- |
| Reference | 65 / 94 / 88 | 67 / 74 / 88 |
| History truncation | 65 / 94 / 78 | 67 / 74 / 88 |
| Input noise | 65 / 94 / 94 | 67 / 74 / 88 |
| Expanded pretraining | 65 / 95 / 94 | 67 / 72 / 88 |

Expanded pretraining's unique supervised corpora are 9,143 (2023 internal), 10,340 (2023 outer and 2024 internal), and 11,611 (2024 outer). Two exposures give 18,286/20,680/23,222 effective supervised rows per epoch, without adding independent labels. Selected pretraining refit durations range from 6 to 37 epochs. The full report preserves each seed's rate score, raw position/target MAE/RMSE, auxiliary GP error, numerator sensitivity and grouped intervals. Training logs preserve unique and effective corpus counts, steps and timings separately.

## Completion and final-model handoff

The [Stage 4 freeze](regular_season_rate_finalization.md#stage-4-freeze-r5-and-verify-the-evaluation-path) should retain the **unaugmented pretrained player-only GRU, c8**, with **`boosted_tree_h3_player` as secondary**. The GRU/tree development near-tie is unchanged (0.6978/0.6989); this round does not establish a GRU win. Final pretraining/fine-tuning durations and the full evaluation contract still need Stage 4. GP remains secondary and rate × 12 remains a pace display.

This round adds three augmentation/exposure treatments to one reference refit. The prior 12 distinct player-GRU hyperparameter settings plus these three new settings/treatments give **15 combinations across those two searches**, with the reference counted once. Earlier negative weighting/workload-share experiments, label revisions and mixed-year diagnostics remain separately disclosed in the [Stage 1 accounting](regular_season_rate_stage1_audit.md); 15 is not a claim about all historical model families/variants or data revisions.

Ignored outputs are under `outputs/regular_season_rates/rates_v2/augmentation/`: `pilot/pilot.json` and `development/{run.json,report.json,summary.md,predictions.jsonl,verification.json,checkpoints/,pretraining/}`. The completed development run is the new compute-ledger tip, SHA-256 **`a16c12abdc4fd18f87836fb38d242422715601e646b8d8d2bb7fc1a8cfb0fecb`**. Subsequent training must chain from that file.

Verification reloaded all **24 transfer and 12 new pretraining checkpoints** and reproduced predictions, masks, scores, raw metrics, grouped intervals and the retain-reference decision. The required subagent review independently checked config/source/script/checkpoint/prediction/report hashes, boundaries, doubled exposures, exact baseline records and the saved decision; no actionable finding remained. No 2025 input artifact, outcome label or model performance was accessed, and original data/runs were not modified.
