# R2 regular-season rate dataset and executable configs

## rates-v2 (labels-v3)

**Stage 2 update (December 2, 2026):** the [reserved-player history audit](reserved_player_history_audit.md) publishes `reserved-history-v3`, a separate 592-example input artifact with 970 accepted historical GP slots (offsets −3/−2/−1: 183/351/436), preserving all 813 originally accepted rates-v2 history GP values. It leaves every 2025 outcome masked and rates-v2/development data unchanged. Historical coverage tables below describe the original builds; the [R5 final runner](regular_season_rate_final_evaluation_v2.md) now explicitly validates and integrates this artifact, with [final 2025 predictions now saved and sealed](regular_season_rate_stage5_predictions.md), with [2025 outcomes subsequently audited and all five variants evaluated once](regular_season_rate_stage6_evaluation.md).

Built November 11, 2026 as **regular-season-rates-v2**: the same builder, base folds and rules as rates-v1, joined to [labels-v3](regular_season_participation_labels.md) instead of labels-v2. R3/R4 were [rerun on it](regular_season_rate_v2_rerun.md) as a post hoc sensitivity check. The frozen v1 results stay on rates-v1.

labels-v3 fails two participation gates, and [`config/regular_season_rates_dataset_v2.json`](../config/regular_season_rates_dataset_v2.json) waives both by name, with reasons. The user approved the waivers on November 11, 2026. The waivers apply only to the pinned accepted-label SHA-256 (`2103b212…`), and each needs a written reason. The builder fails on any unnamed failing gate, any waiver of a passing gate, or any accepted StatCrew label while that gate is waived. It records the gates and waivers in the manifest.

- `acceptance_rules_frozen_before_model_errors`: the v3 source changes came after rates-v1 model errors were seen. They only extend coverage, but any rates-v2 comparison is not pre-registered against those errors.
- `statcrew_validation_met`: the StatCrew tier failed validation, so it is switched off and supplies no accepted labels.

| Non-reserved outcomes | rates-v1 | rates-v2 |
| --- | --- | --- |
| Same-school GP labels / rate pairs | 12,132 / 12,132 | 12,774 / 12,774 |
| Transfer GP labels / rate pairs | 858 / 855 | 897 / 894 |
| Accepted history slots (same-school, offsets −1/−2/−3) | 9,864 / 5,627 / 2,716 | 10,423 / 5,955 / 2,870 |
| Accepted history slots (transfer, non-reserved) | 829 / 692 / 422 | 871 / 732 / 457 |

The fold/position support check passes for both variants. The smallest cells are 22 transfer-train and 5 internal transfer-train rate pairs (rates-v1: 21 and 5). Rebuilding rates-v1 with the updated builder reproduces its output hashes, folds and coverage.

```sh
.venv/bin/python scripts/rate_support.py --labels data/processed/regular_season_participation/labels-v3/labels.jsonl \
  --output outputs/regular_season_rates/support_v3.json
.venv/bin/python scripts/build_rate_dataset.py --config config/regular_season_rates_dataset_v2.json
```

## rates-v1

Frozen November 10, 2026 as **regular-season-rates-v1**. This is the R2 deliverable of the [rate plan](regular_season_rate_plan.md): a shared rate dataset on the frozen `retrospective-v1` folds, executable development configs and a compute pilot. No model was trained to completion. The pilot timed five-epoch fits and recorded no validation or held-out error. `retrospective-v1`, the original forecasts and the reserved 2025 outcomes are untouched.

## Reproduce

From the repository root, after building `labels-v2` ([R1 labels](regular_season_participation_labels.md)):

```sh
.venv/bin/python scripts/rate_support.py
.venv/bin/python scripts/build_rate_dataset.py
.venv/bin/python scripts/run_rates.py pilot
.venv/bin/python -m unittest discover -s tests -p "test_rate_*.py" -v
```

The builder is offline, takes about 4 seconds and is byte-for-byte deterministic. It fails on any hash, join, horizon, cutoff or scale violation. It also checks that every partition has its exact cohort and temporal boundary, that the nested splits disjointly cover their corpus, and that athlete-purged partitions are subsets free of held-out athletes.

| Path | Contents |
| --- | --- |
| [`config/regular_season_rates_dataset.json`](../config/regular_season_rates_dataset.json) | Dataset contract: inputs, reserved years, GP maximum, slot fields, scale minimum |
| [`config/regular_season_rates_dev.json`](../config/regular_season_rates_dev.json) | Executable R3 contract: loss, transforms, ordered grids, selection, persistence, GP converter |
| `scripts/build_rate_dataset.py` | Builder |
| `scripts/rate_models.py` | Loader, fold-local transforms, targets, masked loss, rate score, persistence, GP converter |
| `scripts/run_rates.py` | `pilot`, R3 `development` and `verify` modes ([R3 results](regular_season_rate_development.md)) |
| `data/processed/regular_season_rates/rates-v1/` | `source.jsonl`, `flat.jsonl`, `sequence.jsonl`, `manifest.json` (ignored) |
| `outputs/regular_season_rates/pilot/pilot.json` | Timing, fit plan, compute estimate (ignored) |

## Labels

For each `retrospective-v1` example, outcome GP is the accepted R1 regular-season GP for the same CFBD athlete, school and season. Rates are the original CFBD regular-season totals divided by GP: QB attempts and passing yards, RB carries and rushing yards, WR/TE receptions and receiving yards.

- **GP > 0** with observed totals gives a rate pair. A verified zero total gives a valid zero rate.
- **GP = 0** is a GP label; both rates are undefined and masked. GP = 0 with nonzero production fails the build.
- **Unknown or conflicting GP** masks GP and both rates. Verified totals are kept for bookkeeping.
- **Reserved 2025 outcomes** carry no totals, GP or rates in any output, and the loader drops them. A 2025 outcome with a participation label fails the build.
- Every accepted label must have integer GP in 0..|accepted games| ≤ 14, unique game IDs and no postseason game in its accepted set.
- `numerator_disagreement` is carried per row; every fold has cohort IDs and scales for both `all_accepted` (primary) and `excluding_numerator_disagreement`. The sensitivity drops flagged rows from rate-pair scoring cohorts and scales only. The flag concerns the numerator, so GP labels, training rows and features are unchanged.

Outcome GP labels and complete rate pairs by transfer year:

| Year | Examples | GP labels | Verified GP=0 | Rate pairs | Flagged pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2021 | 147 | 97 | 0 | 97 | 1 |
| 2022 | 259 | 162 | 0 | 162 | 15 |
| 2023 | 342 | 262 | 0 | 262 | 12 |
| 2024 | 459 | 337 | 3 | 334 | 14 |
| 2025 | 592 | reserved | | | |

Same-school pretraining has 12,132 GP labels and rate pairs (no verified zeros) of 17,860. Fold/position counts and evaluation scales are in the [support check](regular_season_rate_support.md); the manifest scales match them.

**Label-qualified cohort.** `retrospective-v1` admits only outcomes with verified regular-season totals, so athletes who never appeared are largely absent. Of 172 pre-2025 transfer outcomes with box-verified zero totals, 61 have GP labels; only three have verified GP = 0. GP supervision is therefore conditional on this cohort. It does not support an unconditional availability or injury claim.

## Input schema

Each of the three calendar slots (offsets −3, −2, −1) holds **count, yards, GP, count/G and yards/G**, each with its own mask, plus the existing roster flags and offset. GP comes from the same R1 label table, keyed by athlete, slot school and season, and only for a verified roster slot. Those seasons end before the August 1 cutoff. Rates are present only where GP > 0 and the total is observed. The flat view is slot-major (15 values and 15 masks); the sequence view is 3 × 5 with identical values. Destination fields and masks are unchanged, and no postseason feature is used.

| Accepted history GP | Offset −3 | Offset −2 | Offset −1 |
| --- | ---: | ---: | ---: |
| Transfer, pre-2025 (of 1,207) | 422 | 692 | 829 |
| Same-school (of 17,860) | 2,716 | 5,627 | 9,864 |
| Reserved 2025 transfer (of 592) | 168 | 305 | 298 |

R1 inventoried no 2025-example history uses, so 2025 inputs only have GP where the same season was inventoried for another example. Before R5, the 2025 histories need the same collection and audit; otherwise the final test has systematically sparser history GP than training.

## Frozen R3 rules

Decided before any R3 training (`regular_season_rates_dev.json`):

- **Supervised rows** are those with an accepted GP label. The totals control uses the same rows.
- **Loss:** masked Huber (δ = 1) on position-standardized targets, weighted 0.5 count, 0.5 yards and 0.1 GP. Each term is the mean over observed rows in the batch.
- **GP output:** `log1p(G)`, inverted with `expm1` and clipped to [0, 14]. The 14-game maximum is a fixed rule (NCAA 12-game cap, Hawaii exemption, conference championship), never the realized GP.
- **Transforms:** neural history and target transforms are fitted on the permitted same-school corpus and shared by matched scratch/pretrained models. Destination transforms and all tabular transforms are fitted on transfer training. Every nested split refits its own.
- **Score and selection:** the primary score is S_v, and selection uses S = mean(S_2023, S_2024) of seed means, on rates only. Durations come from internal transfer validation; pretraining duration comes from the last permitted same-school season. Ties keep candidate order.
- **Grids:** the original three-candidate MLP/GRU/ridge/boosted-tree grids, with the history and destination ablations and the eight-condition matrix.
- **Persistence:** the most recent verified history rate (or GP). Otherwise, the transfer-training position median.
- **Ridge and boosted trees:** one regressor per target (count/G, yards/G, log1p GP), on position-standardized transfer-training targets. Tree iterations are chosen per seed by the internal-validation rate score over staged predictions, then refit; `random_state` = seed. Ridge is seed-invariant.
- **Shared GP converter** for every totals-to-rate conversion (the R3 totals control and the R4 original forecasts): ridge on log G over transfer-training rows with verified G > 0, using three-season history and destination features. α ∈ {1, 10, 100} is chosen by internal-validation MAE in raw games, then refit on transfer training. Output is exp, clipped to [1, 14]. A converter forecast is therefore always positive, so no zero-denominator policy is needed. It is chosen by its own GP error only. R3 reports how often it clips at 1 and at 14.
- **Scale minimum** is ≥ 2 training rate pairs (the thin 2023 internal TE scale is kept).

## Pilot

The pilot times 2024 internal-fold fits on one CPU thread, with numpy/sklearn also pinned to one thread. The R3 plan has 648 neural fit phases with 2,617,200 optimizer-step ceilings. It also has 32 ridge fits (including the converter's selection and refits) and 144 boosted-tree fits (including inner duration fits). The ceiling estimate is **1.05 CPU hours with a 2× margin**, against 11.68 development hours remaining (0.32 already used). The pilot checks its recomputed scales against the manifest. It records 0.0018 cumulative pilot hours of 0.5; two earlier pilot runs (about 13 s) were discarded while fixing thread pinning and fit counts, and are not in that total. R4 purged refits, the GRU order diagnostic and bootstrap intervals are not in this estimate and must be estimated before R4.

## Limits

- One FIU 2017 same-school GP=0 label is suspect but kept (see the R1 labels doc).
- 2025 history GP coverage is partial (above).
- The pilot above timed the R2 runner. After the R3 runner was added it was rerun, chaining pilot hours; see the [R3 results](regular_season_rate_development.md).
