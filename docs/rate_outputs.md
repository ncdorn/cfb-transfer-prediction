# Rate outputs with an auxiliary games-played output

**Next work:** the [regular-season rate plan](regular_season_rate_plan.md) requires a participation audit, a separate regular-season dataset, the full model/pretraining matrix, and then an original-forecast comparison. This completed full-season diagnostic and its configuration remain unchanged; they do not supply that dataset or final-test contract.

Completed November 10, 2026 using the 2023/2024 development folds. Rates are the primary endpoint; reported games played are secondary. **2025 remains unevaluated.** This is a new full-season rate benchmark and its scores cannot be compared numerically with the original regular-season totals score of 0.6256.

## Task and label contract

Each position-specific head predicts three quantities:

- QB: passing attempts/game, passing yards/game, and reported games played.
- RB: carries/game, rushing yards/game, and reported games played.
- WR/TE: receptions/game, receiving yards/game, and reported games played.

Rates and games come from matching ESPN cumulative full-season statistics, including postseason. The regular-season games field had historical inconsistencies in the [exposure audit](player_exposure.md), so regular-season totals are not divided by a full-season denominator. This experiment retains the original eligible transfer events but supplies a separate, versioned label view.

The outcome-year athlete ID, exact normalized full name and destination team ID must agree with the frozen cohort and cached CFBD FBS mappings. Unverified aliases and team disagreements are excluded from the new labels, not automatically repaired. Source absence, inconsistent zero games and unknown production remain masked. The original targets are not overwritten, and no missing count or yard value is fabricated as zero.

All 1,207 pre-2025 events remain in the label table and prediction files. There are 1,066 events with usable reported games; 1,057 also have complete count/yard rate pairs. Coverage is:

| Outcome year | QB | RB | WR | TE | Complete rate pairs / original events |
| --- | ---: | ---: | ---: | ---: | --- |
| 2021 | 24 | 36 | 61 | 9 | 130 / 147 |
| 2022 | 58 | 47 | 103 | 24 | 232 / 259 |
| 2023 | 67 | 57 | 128 | 44 | 296 / 342 |
| 2024 | 85 | 84 | 168 | 62 | 399 / 459 |

The unavailable-label reasons are 129 missing production sources, nine unverified name aliases, two destination-team disagreements, and one unverified zero-game count. Nine additional events have games but incomplete production pairs. These are observed-label cohorts; absence of a source is not evidence of DNP or injury.

Availability therefore means **reported full-season appearances where a positive count can be established**. The model does not estimate an unconditional injury/no-appearance probability. Its availability accuracy cannot establish performance on unknown or verified zero-appearance cases, which this label view does not supply. Brief appearances and full games both count as one game.

## Controlled comparison

[`config/rate_outputs.json`](../config/rate_outputs.json) declares two fixed GRUs and a persistence baseline before evaluation:

1. `totals_and_games`: predict full-season count, yards and log games; convert totals to rates using **predicted games**.
2. `rates_and_games`: directly predict count/game and yards/game, with the same auxiliary log-games output.
3. `persistence`: last observed prior full-season rate and reported games. If a history field is unavailable, use the training-position median as the declared baseline estimate.

Both GRUs have the same 13-field prior-history inputs from the exposure experiment, width 48, position-specific outputs, seeded initialization, optimizer settings and 12,300 parameters. Original history transformations use only the permitted same-school corpus. Exposure moments and new target moments use transfer-training rows only. Each inner chronological split refits its own transformations. No outcome-year games count or production is a predictor.

The target weights are **0.5 count/rate, 0.5 yards/rate, 0.1 log games** after position-specific training-only standardization. The totals control uses the analogous standardized totals losses. Position/target weights use full training-partition observation counts so mini-batch sampling estimates an equal-position objective. Unknown targets receive zero loss weight; fully unlabeled training rows contribute no supervised update. All held-out rows still receive predictions.

The positive games link is exponential, capped at the declared physical ceiling of 17 games. Predictions may be fractional. A nonfinite or zero numerical result fails rather than being replaced by a default. The log-games loss discourages extreme multiplicative errors, but raw games MAE/RMSE are reported. An availability weight of 0.1 is fixed, not tuned on outer development scores.

The primary score is:

```text
S_year = mean over four positions p and two targets t:
         MAE(rate_t on complete observed rate pairs for p) / training_rate_std(p, t)
S_development = (S_2023 + S_2024) / 2
```

Training rate scales use the corresponding transfer-training complete-rate-pair cohort and population standard deviations. Positions, targets and years are weighted equally. Both models and persistence use exactly the same evaluation rows and scales. Early stopping and duration selection use this **rates-only** score; reported-game error never selects a model or duration. Seeds are 0/1/2, with mean seed errors rather than an averaged-prediction ensemble.

The original loss, cohort sizes and normalization differ, so a rate score of 0.6666 is not a regression from the old totals score of 0.6256. Multiplying rate and games point forecasts is a diagnostic construction, not generally an estimate of expected season production. Realized games are used only in labels/scoring, never to turn a forecast into a rate or total.

## Results

Lower scores/errors are better.

| Model | 2023 rate score | 2024 rate score | Equal-year rate score | Reported-games MAE |
| --- | ---: | ---: | ---: | ---: |
| Persistence | 0.745740 | 0.797117 | 0.771428 | 3.838 |
| Totals plus predicted games | 0.736650 | 0.761218 | 0.748934 | 3.195 |
| Direct rates plus predicted games | **0.653716** | **0.679523** | **0.666619** | 3.198 |

Direct rates improve the primary score by **0.082315**, or **11.0%**, relative to the matched totals-plus-games control. The paired athlete bootstrap interval is [-0.104128, -0.060048]; the destination bootstrap interval is [-0.100590, -0.064421]. The point estimate improves in both development years and both intervals exclude zero.

Against persistence the improvement is **0.104809 / 13.6%**, with athlete interval [-0.141290, -0.062506] and destination interval [-0.135808, -0.075027]. All 1,000 draws were usable in both groupings. These are conditional development comparisons; they exclude repeated-experiment and model-selection uncertainty and do not establish future-season gains.

Raw errors below average seeds and years equally:

| Position | Count/game MAE: totals control → direct rates | Yards/game MAE: totals control → direct rates |
| --- | --- | --- |
| QB | 10.90 → **9.10 attempts** | 84.70 → **68.76 passing yards** |
| RB | 3.82 → **3.66 carries** | 20.07 → **19.51 rushing yards** |
| WR | 1.26 → **1.11 receptions** | 18.36 → **16.18 receiving yards** |
| TE | 0.82 → **0.74 receptions** | 10.35 → **9.25 receiving yards** |

The rate improvement is visible in every position for both targets. Reported-games error is essentially unchanged between the two GRUs, at about 3.2 games, versus 3.84 for persistence. This supports prioritizing rate outputs without claiming that the availability problem is solved. Per-year, per-seed, per-position MAE/RMSE and diagnostic full-season totals are retained in `run.json`.

Howard illustrates why aggregate gains do not guarantee an individual gain. The direct-rate model forecasts 28.66 attempts/game, 207.62 yards/game and 9.61 games, versus his full-season labels of 26.44 attempts/game, 250.63 yards/game and 16 games. The earlier human comparison used a 12-game regular-season horizon and is not a matched comparison with these full-season values.

## Reproduce and verify

With the existing Phase 1, exposure and prior development artifacts:

```sh
.venv/bin/python scripts/rate_targets.py plan
.venv/bin/python scripts/rate_targets.py fetch
.venv/bin/python scripts/rate_targets.py build
LOKY_MAX_CPU_COUNT=1 .venv/bin/python -m unittest discover -s tests -p test_rate_outputs.py -v
LOKY_MAX_CPU_COUNT=1 .venv/bin/python scripts/diagnose_rate_outputs.py run
.venv/bin/python scripts/diagnose_rate_outputs.py verify
```

The public-source fetcher reuses existing historical statistics and retrieves missing statistics/identity responses in a single connection-reusing curl batch. The initial build needed **2,310 new snapshots**, below its declared 2,500-request ceiling; no CFBD quota was consumed. It records status, retrieval time and hashes. Valid responses are cached even if another request fails, but any transport/server failure stops successful completion without retry or an empty-data substitution. A recorded 404/204 means unknown labels. The offline builder fails if a required file is absent or malformed.

Use new output directories for repeats and update `prior_run` in a copied configuration to carry forward the latest cumulative compute. `--dataset-dir`, `--exposure-dir`, `--label-dir` and `--config` accept alternate inputs. Use the [temporary locked Python environment](phase4_pretraining.md#reproduce) if needed; no new Python dependency was introduced. Fetching requires the installed curl client.

Artifacts are ignored by Git:

- `data/raw/espn_rate_targets/`: outcome-season statistics and identity snapshots, with earlier statistics reused from the exposure cache.
- `data/processed/rate_targets/labels.json`, `manifest.json`: rate/appearance masks, exclusions and source provenance.
- `outputs/rate_outputs/development/`: run, predictions, 12 checkpoints, summary and verification.

All **65 repository tests pass**. All **12 model checkpoints** reproduce saved predictions and metrics exactly; both persistence folds are also verified. Checks cover training-only transformations, predicted-game conversion without outcome-game leakage, independent rate selection, identity exclusions, unknown-label masking, checkpoint corruption and the reserved-year guard. Existing two-output checkpoints retain their shapes and behavior.

Recorded cumulative development usage is **0.318480 CPU hours** of 12; cumulative pilot usage is **0.001188 hours** of its separate 0.5-hour allowance. The original benchmark and frozen Phase 5 artifacts are preserved. This exploratory rate result warrants subsequent robustness checks and a separately frozen rate contract before any 2025 evaluation.
