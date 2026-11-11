# Phase 3 scratch sequence model

Completed October 20, 2026 on the frozen [retrospective-v1 dataset](phase1_dataset.md), with no API requests. Scratch GRUs improve over the matched three-season MLPs on the 2023/2024 development average. Destination context does not improve the selected GRU's average. These are development results; **2025 remains unevaluated** and the original historical-position/destination-timing limitations still apply.

## Reproduce

After building Phase 1 and running the [Phase 2 baselines](phase2_baselines.md):

```sh
LOKY_MAX_CPU_COUNT=1 .venv/bin/python -m unittest discover -s tests -p test_phase3.py -v
LOKY_MAX_CPU_COUNT=1 .venv/bin/python scripts/run_phase3.py pilot --prior-run outputs/phase2/development/run.json --output-dir outputs/phase3/pilot
LOKY_MAX_CPU_COUNT=1 .venv/bin/python scripts/run_phase3.py development --prior-run outputs/phase2/development/run.json --output-dir outputs/phase3/development
.venv/bin/python scripts/summarize_phase3.py
```

`--prior-run` must point to the latest run accounting for cumulative development compute, including any intervening diagnostics. The recorded run used `outputs/phase2/random_split_80_20_diagnostic/run.json` for both commands, carrying forward 0.0228 CPU hours. The commands above apply when only the original baseline has run. `--prior-pilot` defaults to the Phase 2 pilot. For repetitions, use fresh output directories, pass the latest development report and pilot, and point development's `--pilot` at the new pilot. Pilot hashes bind the implementation, configuration, data, baseline, and prior report; changing those requires a fresh pilot. Existing outputs are never overwritten by training.

The configuration is [`config/phase3.json`](../config/phase3.json). No dependencies, dataset fields, Phase 2 settings, or prior experiment artifacts were changed. The reserved 2025 examples are excluded by the shared loader before modeling.

## Model and protocol

The model reuses the existing single-layer GRU, position projection, learned missing-history vector, optional one-layer destination encoder, one-layer fusion network, and four two-target position heads. It processes all three calendar slots, oldest to newest. Each seven-field token contains scaled count/yards, their observation masks, roster-presence/verification flags, and calendar offset. Missing calendar slots stay in place; there is no inferred pre-career padding or compaction. Histories with no observed count/yard fields use the learned missing-history vector. Position determines the output head.

Player-feature and position-target transformations use the same permitted same-school rows as the scratch MLP. This fits moments only; **no representation weights are pretrained**. Destination transformations use transfer-training rows. Internal duration selection for outer year `v` uses transfer validation year `v-1` and transformations fitted on outcomes strictly before `v-1`; outer refits use outcomes strictly before `v`. Both architectures use the same scaled masked Huber loss, AdamW, batch size 64, 200-epoch ceiling, patience 20, transfer rows, and fixed seeds 0/1/2. Internal early stopping and outer selection use the frozen position-balanced normalized yards MAE. Evaluation retains all 342/459 held-out transfers, including missing histories.

The predeclared three configurations are widths 24/48 at learning rate 0.001 and width 48 at 0.0003, all with weight decay 0.01. Configuration order resolves exact selection ties. These pair with Phase 2 MLP widths 32/64/64 and identical optimizer settings, with similar parameter counts:

| Widths: MLP / GRU | Player-only parameters: MLP / GRU | Destination-aware parameters: MLP / GRU |
| --- | ---: | ---: |
| 32 / 24 | 3,240 / 3,320 | 4,680 / 4,208 |
| 64 / 48 | 10,568 / 11,240 | 15,496 / 14,168 |

All networks remain below the frozen 100,000-parameter ceiling. The selected architectures can choose different capacities, so the report also compares each paired configuration separately.

## Development results

Scores average errors across seeds and then equally across positions and seasons; they are not ensemble-prediction scores. Lower is better.

| Model | 2023 | 2024 | Equal-year mean |
| --- | ---: | ---: | ---: |
| Persistence | 0.6849 | 0.7487 | 0.7168 |
| Constant position median (post hoc; see [Phase 2](phase2_baselines.md#development-results)) | 0.7006 | 0.6951 | 0.6978 |
| Three-season player-only MLP | 0.6654 | 0.6417 | 0.6536 |
| Three-season destination-aware MLP | 0.6355 | 0.6590 | 0.6472 |
| Player-only GRU, width 48 | 0.6368 | 0.6397 | **0.6382** |
| Destination-aware GRU, width 24 | 0.6300 | 0.6488 | 0.6394 |

Both selected GRUs use learning rate 0.001. Their seed-score standard deviations are 0.0067/0.0034 (player-only, 2023/2024) and 0.0152/0.0083 (destination-aware). Their training scores average 0.6027 and 0.5921. The original one-season destination-aware MLP scores 0.6382 (unrounded 0.638170); the best GRU scores 0.638237, so **Phase 3 does not improve the best Phase 2 development average**.

| Paired score difference | Difference | Athlete bootstrap 95% interval |
| --- | ---: | --- |
| Player-only GRU minus matched-history MLP | -0.0153 | [-0.0252, -0.0065] |
| Destination-aware GRU minus matched-history MLP | -0.0079 | [-0.0159, -0.0007] |
| Destination-aware GRU minus player-only GRU | +0.0012 | [-0.0115, +0.0135] |

The 1,000 paired bootstrap draws resample athletes across folds, preserving equal position/year weighting and fixed evaluation scales. Seed errors are averaged before resampling. These intervals condition on model selection and omit selection uncertainty and multiple-comparison adjustment. They do not establish final-test gains.

At paired configuration indices 0/1/2, GRU-minus-MLP differences are -0.0089/-0.0418/-0.0177 without destination context and -0.0130/-0.0026/+0.0004 with context. The latter two destination-aware intervals include zero. This supports a development gain for some similarly sized configurations, rather than a uniform architectural improvement.

Selected player-only GRU component errors below average seeds. Counts mean QB attempts, RB carries, and WR/TE receptions.

| Year | Position | Count MAE | Count RMSE | Yards MAE | Yards RMSE |
| --- | --- | ---: | ---: | ---: | ---: |
| 2023 | QB | 99.61 | 131.04 | 736.57 | 980.19 |
| 2023 | RB | 53.34 | 63.57 | 267.12 | 329.68 |
| 2023 | WR | 15.25 | 19.70 | 210.39 | 277.02 |
| 2023 | TE | 8.71 | 11.90 | 100.38 | 138.46 |
| 2024 | QB | 110.14 | 136.50 | 812.38 | 1018.69 |
| 2024 | RB | 47.79 | 60.84 | 254.09 | 316.26 |
| 2024 | WR | 12.38 | 16.37 | 175.11 | 229.84 |
| 2024 | TE | 7.59 | 10.30 | 91.78 | 126.45 |

Aggregate gains can conceal regressions: for example, 2023 TE yards MAE remains worse than persistence's 94.72. Full per-position/target and history-depth results for both context variants and all seeds are saved.

## Order diagnostic

For each selected GRU checkpoint, reverse the three complete scaled tokens at inference, carrying their values, observation masks, roster flags, and original calendar offsets together. This changes recurrent traversal while retaining the token information. It uses the 239/299 held-out examples with at least two observed history seasons. Training, preprocessing, and model selection remain chronological.

Reversed-minus-normal score differences are +0.0146 (player-only; interval [-0.0120, +0.0421]) and +0.0056 (destination-aware; [-0.0171, +0.0271]). Both intervals include zero. Reversal slightly worsens the aggregate point estimates, but does not establish a reliable traversal-order gain. This is an inference sensitivity, not a retrained permutation ablation or evidence that chronology alone explains the GRU-versus-MLP difference.

## Compute, verification, and artifacts

The fresh five-epoch pilot includes chronological validation overhead and uses only 2022-or-earlier transfer outcomes. It estimated a 0.095-hour development ceiling with a two-times margin. The development run took **21.44 seconds / 0.00596 CPU hours**, bringing recorded cumulative development consumption to **0.0288 hours** of the shared 12-hour limit. Cumulative recorded pilot consumption is 0.000424 hours of its separate 0.5-hour allowance. Phase 3 has 36 outer fits plus 36 internal duration-selection fits. No pretraining or final-test fit was performed.

Ignored artifacts under `outputs/phase3/`:

- `pilot/pilot.json`: throughput, step ceiling, parameter counts, prior compute, and provenance.
- `development/run.json`: configurations, seed/fold metrics, training errors, durations, learning curves, preprocessing fingerprints, paired comparisons, and order diagnostics.
- `development/checkpoints/`: all 36 GRU checkpoints, including encoder type, settings, fitted preprocessing, and state dictionaries.
- `development/predictions.jsonl` and `order_predictions.jsonl`: exact evaluation IDs/order and normal/reversed predictions.
- `development/summary.md`, `diagnostics.json`, and `capacity_comparisons.json`: selected results, position/history slices, and paired configuration comparisons.

All 39 repository tests pass. The focused tests cover variable token lengths, retained calendar gaps, learned all-missing histories, zero versus unknown observations, masked labels, temporal boundaries, artifact corruption, and end-to-end checkpoint/order-prediction reproduction. The standalone summarizer verifies all 36 real checkpoints against saved predictions and metrics exactly and checks the preserved baseline prediction hashes and row order.

The flat-data SHA-256 remains `95860328e64e64c3e078f7178f875648c02031e94e832dc5171b36c1d96c5264`; the Phase 3 configuration SHA-256 is `72e358bdf33ab70127543b4be74f551e5d414bb01cabe6a055d92f7f307e6d14`. Generated data, outputs, and checkpoints stay outside Git. [Phase 4 same-school pretraining](phase4_pretraining.md) is now complete for both matched-history encoders; it does not improve the best development score. Next are Phase 5 robustness checks and model-selection freezing.
