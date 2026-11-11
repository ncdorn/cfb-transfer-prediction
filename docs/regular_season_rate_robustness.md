# R4 regular-season rate robustness and original-forecast comparison

Run November 10, 2026. This is the R4 deliverable of the [rate plan](regular_season_rate_plan.md). It checks the robustness of the verified [R3 development results](regular_season_rate_development.md), then compares them with the original archived regular-season totals forecasts (Phase 5 frozen selection). The reserved 2025 test was not evaluated, and no model was retuned.

The rules are in [`config/regular_season_rates_r4.json`](../config/regular_season_rates_r4.json). They were declared before any R4 output existed, but after the R3 results and one exploratory original-forecast diagnostic. They follow the plan and the Phase 5 precedent. A pre-run review found one gap against the contract: the realized-GP oracle ran in only one direction. That gap and minor hash-pinning and fail-loud gaps were fixed before the run.

## Reproduce

```sh
.venv/bin/python scripts/run_rates_r4.py run
.venv/bin/python scripts/run_rates_r4.py verify
.venv/bin/python -m unittest discover -s tests -p "test_rate_*.py" -v
```

`scripts/run_rates_r4.py` imports R3's fitting code from `run_rates.py` unchanged, so the R3 run still verifies. It requires the complete, verified R3 run with unchanged code, configuration and data. Outputs (ignored) go to `outputs/regular_season_rates/r4/`:

- `run.json`: compute, purge plan, purged fits and lineage.
- `report.json`: every result below plus the selection record.
- `purge/`: checkpoints, pretraining and predictions.
- `summary.md` and `verification.json`.

**Verify** reloads all 48 purged checkpoints and reproduces their predictions, GP forecasts and scores. It checks the 36 purged pretraining checkpoints and their fine-tune links, then recomputes the full report from saved predictions. Everything matched exactly.

**Compute:** 0.039 CPU hours, against an estimated ceiling of 0.338 hours with a 2× margin made before training. Cumulative development use is 0.484 of 12 hours. A few dry runs of the analysis code with no training (about 10 s each, using R3 predictions in place of purged ones) are not counted. Their outputs were not used.

**Intervals** are 95% percentile intervals from 1,000 paired cluster-bootstrap draws (seed 0), grouped by athlete or by destination school across both years. Year/position cells keep equal weight, and all draws were valid. They condition on the selected configurations and exclude selection and tuning uncertainty. Differences are model minus reference S; negative favors the model.

## Paired comparisons (full rate-pair cohort)

The athlete and destination intervals agree closely throughout. The athlete interval is shown, and the destination interval is noted only where its conclusion differs.

| Comparison | Difference | Athlete 95% |
| --- | ---: | --- |
| MLP pretrained − scratch, player | −0.031 | [−0.056, −0.005] |
| MLP pretrained − scratch, destination | −0.020 | [−0.043, +0.005] |
| GRU pretrained − scratch, player | −0.035 | [−0.061, −0.005] |
| GRU pretrained − scratch, destination | −0.019 | [−0.032, −0.006] |
| GRU − MLP, scratch player / destination | −0.003 / −0.013 | [−0.015, +0.009] / [−0.026, +0.001] |
| GRU − MLP, pretrained player / destination | −0.007 / −0.012 | [−0.022, +0.010] / [−0.025, +0.000]¹ |
| GRU − MLP, totals control player / destination | −0.042 / −0.007 | [−0.071, −0.014] / [−0.027, +0.015] |
| Destination − player, GRU scratch | −0.024 | [−0.044, −0.004] |
| Destination − player, others | −0.032 to +0.014 | all include 0 |
| Three − one season, boosted tree destination | −0.022 | [−0.037, −0.005] |
| Three − one season, others | −0.014 to +0.018 | all include 0 |
| Rates − totals control (four conditions) | −0.12 to −0.16 | all exclude 0 |
| Every rate model − persistence | −0.105 to −0.157 | all exclude 0 |
| Totals control − persistence (four) | +0.015 to +0.057 | all include 0 |

¹ The destination-grouped interval excludes zero: [−0.023, −0.001].

**Not a declared pair (post hoc):** the champion boosted tree beats GRU pretrained/destination by 0.007 (athlete interval [−0.017, +0.032]) and ridge h3/destination by 0.013 ([−0.006, +0.035]). The top of the table is not separable.

**Complete inputs** (156/222 rate pairs, every position present) are noisier. Pretraining gains for MLP player hold (−0.035 [−0.068, −0.000]); the other three conditions point the same way, with intervals that include 0.

## Athlete purge

The eight selected matrix configurations were refit with held-out athletes removed from every transfer and same-school partition. Internal transfer-validation athletes were also removed from every other internal partition. All transforms, scales, pretraining durations, encoders and transfer durations were refit at the purged boundaries.

| Fold | Transfer train | Internal train | Pretraining corpus | Internal pretraining |
| --- | ---: | ---: | ---: | ---: |
| 2023 | 365 (of 406) | 130 (of 147) | 14,450 (of 14,969) | 12,799 (of 13,433) |
| 2024 | 678 (of 748) | 343 (of 406) | 15,842 (of 16,461) | 14,170 (of 14,969) |

The purge removes earlier same-school seasons, and also earlier transfer seasons, of held-out athletes. Purged-minus-unpurged differences therefore mix overlap removal with less training data. Within the duration-selection splits, athletes may appear in both duration-train and duration-validation seasons (a temporal split). The contract purges only held-out and internal transfer-validation athletes.

**Within the purge, pretraining still helps all four conditions:**

| Condition | Purged pretrained − scratch | Athlete 95% |
| --- | ---: | --- |
| MLP player | −0.026 | [−0.052, −0.001] |
| MLP destination | −0.022 | [−0.038, −0.006] |
| GRU player | −0.013 | [−0.030, +0.005] |
| GRU destination | −0.015 | [−0.029, −0.000]² |

² The destination-grouped interval is [−0.032, +0.000].

The GRU gains shrink (player −0.035 → −0.013, destination −0.019 → −0.015); the MLP gains are similar (−0.031 → −0.026, −0.020 → −0.022). Within the purge, GRU − MLP is −0.024 [−0.045, −0.006] for scratch player models and includes zero elsewhere.

**Purged minus unpurged (frozen scales, identical rows):** +0.022 [+0.008, +0.036] for GRU scratch/destination and +0.026 [+0.009, +0.043] for GRU pretrained/destination. The other six include zero (−0.014 to +0.014). The best R3 neural model therefore benefited from held-out athletes' earlier seasons and the extra training rows; the purge cannot separate the two. Within the purge its mean purged-scale S (0.723) is no longer the best neural score; GRU pretrained/player (0.712) is.

## GRU order diagnostic

Reversing the three calendar tokens at inference, on 188/223 rate pairs with at least two observed seasons, changes S by −0.007 to +0.006. All intervals include zero (for example, GRU pretrained/destination +0.006 [−0.020, +0.035]). As in Phase 3, there is no evidence that the GRU depends on chronological traversal. This is an inference sensitivity, not a retrained permutation.

## Slices

S on each slice (2023 / 2024), shown only when every position has a rate pair in that slice. Counts are rate pairs. All slice results are in `report.json`.

| Slice | Pairs | Persistence | Constant median (post hoc) | Ridge h3 dest. | Boosted tree h3 dest. | GRU pretrained dest. | GRU totals dest. |
| --- | --- | --- | --- | --- | --- | --- | --- |
| All | 262 / 334 | 0.856 / 0.841 | 0.789 / 0.784 | 0.709 / 0.701 | 0.706 / 0.678 | 0.723 / 0.674 | 0.925 / 0.811 |
| Complete input | 156 / 222 | 0.852 / 0.869 | 0.818 / 0.805 | 0.735 / 0.745 | 0.752 / 0.751 | 0.759 / 0.729 | 0.817 / 0.828 |
| No history | 30 / 53 | 0.816 / 0.802 | 0.816 / 0.802 | 0.655 / 0.575 | 0.467 / 0.419 | 0.510 / 0.441 | 1.605 / 0.760 |
| One season | 44 / 58 | 0.760 / 0.814 | 0.672 / 0.705 | 0.660 / 0.695 | 0.764 / 0.705 | 0.705 / 0.694 | 0.911 / 0.802 |
| Two+ seasons | 188 / 223 | 0.897 / 0.870 | 0.831 / 0.807 | 0.736 / 0.736 | 0.731 / 0.741 | 0.759 / 0.731 | 0.827 / 0.828 |
| Tier: game level | 129 / 130 | 0.859 / 0.797 | 0.725 / 0.740 | 0.680 / 0.662 | 0.694 / 0.639 | 0.687 / 0.635 | 0.856 / 0.817 |
| Tier: season − verified postseason | 80 / 139 | 0.846 / 0.900 | 0.908 / 0.839 | 0.769 / 0.770 | 0.761 / 0.764 | 0.764 / 0.768 | 0.992 / 0.854 |
| Tier: season, no postseason | 53 / 65 | 0.847 / 0.809 | 0.779 / 0.758 | 0.692 / 0.650 | 0.649 / 0.590 | 0.741 / 0.575 | 0.979 / 0.727 |
| GP 1–3 | 28 / 35 | 0.612 / — | 0.551 / — | 0.611 / — | 0.583 / — | 0.566 / — | 0.960 / — |
| GP 4–6 | 34 / 56 | 0.942 / 0.740 | 0.768 / 0.691 | 0.760 / 0.696 | 0.774 / 0.604 | 0.808 / 0.687 | 1.141 / 0.881 |
| GP 7+ | 200 / 243 | 0.864 / 0.849 | 0.818 / 0.793 | 0.708 / 0.694 | 0.707 / 0.697 | 0.730 / 0.679 | 0.832 / 0.779 |

2024 GP 1–3 has no TE, so it has no S; its per-position errors are saved. Slice S values use the full-cohort scales and compare models within a slice, not slices with each other. Small cells (one 2023 RB with no history, one GP 1–3 RB) make some slice scores unstable. Realized GP only stratifies evaluation; it is never an input, and these slices do not establish any injury or experience effect.

**Constant median (post hoc).** Added November 11, 2026, after R4; it is not part of the R4 contract and changes no selection. Each held-out player gets the transfer-training median rate for their position (see the [R3 table](regular_season_rate_development.md)). `scripts/constant_median_baseline.py` computes it with R4's slice definitions and fails unless its refitted persistence reproduces every persistence slice score above; it does. With no history, persistence falls back to the same medians, so the two match. Ridge, the boosted tree and GRU pretrained/destination beat the constant on 55 of 63 model slice-years. The eight exceptions are all in slices of 28–56 pairs: one season in 2023 (constant 0.672; boosted tree 0.764, GRU 0.705), GP 1–3 in 2023 (constant 0.551, better than all three), and GP 4–6 (2023 boosted tree and GRU; 2024 ridge). The GRU totals control beats the constant on only 5 of 21 slice-years.

**Verified GP = 0:** none in 2023 and three in 2024 (no rate error). Seed-mean GP forecasts for these three are 13/11/7 games for persistence, 8.9/10.2/1.9 for the boosted tree and 9.0/10.8/2.9 for GRU pretrained/destination.

## Original-forecast comparison

**Lineage.** The R4 config pins the frozen Phase 5 contract (`8f9a88c0…`). That hash and the Phase 5 run hash match Phase 5's own `verification.json`. Every source run and prediction hash matches the contract, and the retrospective-v1 flat and manifest hashes match. All 19 frozen models' archived development predictions reproduce every recorded per-fit metric on identical held-out rows. They were verified, not refit. Original and rate datasets have identical held-out rows and totals labels.

**Conversion.** The shared R3 converter (ridge on log G, α = 10 in both years, held-out GP MAE 3.14 / 3.06) was rebuilt and matched R3 exactly. Original totals divided by it give a rate forecast for all 262 / 334 rate pairs. Retention is 100% of both the rate cohort and the original 342 / 459 held-out rows (backed by a held-out row-identity check). In the totals direction, each new rate forecast is multiplied by the same converter GP, and is scored on the original's verified-total cohort with its original scales.

| New minus original | Rates S | Athlete 95% | Totals (normalized yards) | Athlete 95% |
| --- | ---: | --- | ---: | --- |
| New champion (boosted tree h3 dest.) − original champion (GRU scratch player) | −0.059 | [−0.094, −0.020] | +0.011 | [−0.007, +0.032] |
| GRU pretrained dest. − original champion | −0.052 | [−0.084, −0.018] | +0.016 | [−0.003, +0.034] |
| GRU scratch player − original GRU scratch player (same family) | −0.010 | [−0.050, +0.033] | +0.035 | [+0.012, +0.057] |
| Persistence − original persistence | −0.181 | [−0.232, −0.134] | −0.041 | [−0.068, −0.013] |
| Same-name neural conditions (10: 8 matrix + one-season MLPs) | −0.010 to −0.076 | 8 of 10 exclude 0³ | +0.003 to +0.035 | 1 of 10 excludes 0 (worse) |
| Same-name tabular conditions (8) | −0.057 to −0.124 | all exclude 0 | −0.009 to −0.032 | 4 of 8 exclude 0 (better) |

³ 7 of 10 with destination grouping (one-season MLP destination includes 0). The contract's pair list names the matrix and tabular conditions; the one-season MLP pairs were added as same-name references.

In normalized yards (original scales), the original champion scores 0.6137 / 0.6374 (0.6256, the frozen value). The new champion's rate × converter construction scores 0.6308 / 0.6432. Using the model's own GP head instead is slightly worse (0.6339 / 0.6582). Normalized yards is the original score and a secondary metric here; paired intervals exist only for it. Raw totals MAE (count / yards) is mixed across positions:

| Model | Year | QB | RB | WR | TE |
| --- | --- | --- | --- | --- | --- |
| Original champion | 2023 | 103.0 / 754 | 49.1 / 253 | 14.7 / 200 | 8.2 / 94 |
| Original champion | 2024 | 109.4 / 812 | 47.6 / 252 | 12.3 / 173 | 7.5 / 92 |
| New champion × converter | 2023 | 102.2 / 740 | 53.9 / 269 | 15.3 / 213 | 7.5 / 92 |
| New champion × converter | 2024 | 104.5 / 779 | 50.7 / 265 | 12.2 / 172 | 7.6 / 95 |
| GRU pretrained dest. × converter | 2023 | 95.8 / 705 | 54.1 / 283 | 15.5 / 210 | 8.7 / 99 |
| GRU pretrained dest. × converter | 2024 | 101.0 / 757 | 49.5 / 267 | 12.4 / 173 | 7.4 / 96 |

The new models are better for QBs and worse for RBs in both years; WR and TE are close. RMSE and every model are in `report.json`.

**Interpretation:**

- **In rate space, the new models beat the converted originals.** For neural models, the edge disappears or reverses in totals space, which is consistent with a conversion penalty: a totals forecast divided by an independently forecast GP loses accuracy. The penalty here is smaller than for R3's own totals control (original GRU scratch player 0.751 S vs 0.864), whose totals forecasts were also weaker (0.683 vs 0.626 normalized yards).
- **In totals space (normalized yards), the new neural rate models do not beat the original neural totals forecasts.** The new champion is +0.011 (interval includes zero). The same-family scratch GRU is worse, +0.035, with an interval that excludes zero.
- **New tabular and persistence models beat their original totals counterparts even in totals space** (normalized yards; all point estimates negative; persistence and 4 of 8 tabular intervals exclude zero). This credits the new rate pipeline as a whole: it also adds history GP and per-game rate inputs and was retuned, so it does not isolate the rate target.
- **Neither space alone is the right yardstick.** Each comparison penalizes the forecast that had to be converted. The defensible claim is narrow: the rate benchmark changes which models win (boosted trees and pretrained encoders), but it does not establish a better season-total forecast than the original neural champion.

**Oracle diagnostics (realized GP, not forecasts).** Original totals divided by realized GP score S 1.24 / 1.33 for the original champion and 1.42 / 1.58 for persistence. Smoothed totals divided by low realized GP blow up. New rates × realized GP give normalized yards of 0.515 / 0.501 (boosted tree) and 0.533 / 0.492 (GRU pretrained/destination), on rows with GP labels. That shows how much of the totals error is exposure. Neither direction is a preseason forecast or evidence of improvement.

### Post hoc: totals error by realized games played

Added November 10, 2026, after R4. Under the later [endpoint decision](regular_season_rate_plan.md#r5-freeze-the-revised-final-test-contract) (per-game rates only; totals shown as rate × 12), this is historical context, not an endpoint. It is **not part of the R4 contract**: no model was fit or retuned, and it does not change the selection record. It asks whether the rate models do better in totals space for players whose availability varied. It splits the normalized-yards comparison above by realized outcome GP, which only groups rows and is never an input. Buckets were declared before computing.

```sh
.venv/bin/python scripts/diagnose_rate_gp_strata.py
```

The script reuses R4's input checks (`load_inputs`, `original_forecasts`) and asserts that it reproduces R4's totals scores. Output (ignored) goes to `outputs/regular_season_rates/r4_gp_strata/report.json`.

Δ is new × converter minus the original champion, in normalized yards; negative favors the new model. "Pooled" weights rows equally. "Balanced" keeps equal year/position cells, as R4 does. Intervals are 95% athlete cluster bootstraps. A balanced interval is withheld when fewer than 95% of draws contain every cell or a cell has one row.

| Realized GP | Rows (2023 / 2024) | Converter GP / realized | Boosted tree Δ pooled | Balanced | GRU pretrained dest. Δ pooled | Balanced |
| --- | --- | --- | --- | --- | --- | --- |
| 1–3 | 28 / 35 | 6.9 / 1.9 | −0.048 [−0.101, +0.005] | withheld¹ | −0.042 [−0.099, +0.013] | withheld¹ |
| 4–6 | 34 / 56 | 7.7 / 4.7 | −0.086 [−0.140, −0.034] | −0.039 [−0.102, +0.023] | −0.084 [−0.135, −0.032] | −0.046 [−0.096, +0.004] |
| 7–9 | 38 / 41 | 7.8 / 8.2 | −0.062 [−0.119, −0.001] | −0.042 [−0.113, +0.031] | −0.039 [−0.097, +0.018] | −0.015 [−0.088, +0.064] |
| 10–14 | 162 / 202 | 8.9 / 11.6 | +0.054 [+0.026, +0.081] | +0.083 [+0.045, +0.117] | +0.051 [+0.026, +0.075] | +0.075 [+0.041, +0.106] |
| Unknown | 80 / 122 | 7.9 / — | +0.021 [−0.013, +0.057] | +0.020 [−0.015, +0.058] | +0.019 [−0.009, +0.050] | +0.025 [−0.001, +0.056] |

¹ One cell has a single row, and the balanced point estimate flips sign (+0.047 for the boosted tree). The three verified GP = 0 rows (2024) are too few to read; they are in the output.

**Realized GP is tied to the outcome.** Low-GP rows have low realized totals, so any model that forecasts lower totals looks better in low-GP buckets and worse in full seasons, whatever its skill. The new models forecast lower than the original from 4 to 14 GP (balanced signed bias 0.443 vs 0.487 at 4–6, 0.198 vs 0.263 at 7–9, −0.463 vs −0.380 at 10–14 for the boosted tree). Persistence, which has no rate-target advantage, is the best balanced score at 4–6 GP (0.515, against 0.571 for the original and 0.524–0.532 for the new models) and on Unknown (0.583). The bucket pattern therefore cannot separate rate-target robustness from a level shift.

- **Partial seasons (4–9 GP):** point estimates favor the new models. Pooled intervals exclude zero for both models at 4–6 GP and for the boosted tree at 7–9; every balanced interval includes zero.
- **Full seasons (10–14 GP, 364 of 801 rows):** the original is better under both weightings. The same-family scratch GRU player model is also worse here (pooled +0.074 [+0.044, +0.105]).
- **The converter barely separates availability.** Its mean forecast ranges only from 6.9 to 8.9 games across buckets and under-forecasts full-season players by about 2.8 games. One untested hypothesis: the original totals model learns production and availability jointly, and a rate times an independent GP forecast loses that link.

This does not show that the rate target is robust to missed games. It does show that the GP forecast barely discriminates availability, which limits totals built from rates. It is post hoc on the development folds, excludes selection uncertainty, and is not evidence about injury or availability causes.

## Development selection record

`report.json` → `selection_record` records each variant's configuration, settings, per-year seed-mean scores and per-seed durations. The **development champion is `boosted_tree_h3_destination`** (c2: 15 leaves, l2 = 10), by lowest R3 S among rate-output models. Its lead over the best neural and ridge models is not resolved by the intervals above. The athlete purge also showed that the best neural R3 condition was helped by held-out athletes' earlier seasons and the extra training rows they bring. Final-refit durations and the frozen test procedure are R5. Original predictions and the Phase 5 frozen contract are unchanged.

## Limits

- Intervals exclude selection and sequential-tuning uncertainty. Two development years cannot establish across-year generalization.
- Tree seeds have no effect (R3), so tree "seed means" are single fits.
- The R3 runner's two failure-accounting edge cases remain in `run_rates.py`, which is unchanged so that R3 verification still holds. They did not trigger. The R4 runner has its own failure path.
- GP supervision and slices are conditional on the label-qualified cohort (R2). There is no claim about availability or injury.
