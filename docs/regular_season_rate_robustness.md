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

| Slice | Pairs | Persistence | Ridge h3 dest. | Boosted tree h3 dest. | GRU pretrained dest. | GRU totals dest. |
| --- | --- | --- | --- | --- | --- | --- |
| All | 262 / 334 | 0.856 / 0.841 | 0.709 / 0.701 | 0.706 / 0.678 | 0.723 / 0.674 | 0.925 / 0.811 |
| Complete input | 156 / 222 | 0.852 / 0.869 | 0.735 / 0.745 | 0.752 / 0.751 | 0.759 / 0.729 | 0.817 / 0.828 |
| No history | 30 / 53 | 0.816 / 0.802 | 0.655 / 0.575 | 0.467 / 0.419 | 0.510 / 0.441 | 1.605 / 0.760 |
| One season | 44 / 58 | 0.760 / 0.814 | 0.660 / 0.695 | 0.764 / 0.705 | 0.705 / 0.694 | 0.911 / 0.802 |
| Two+ seasons | 188 / 223 | 0.897 / 0.870 | 0.736 / 0.736 | 0.731 / 0.741 | 0.759 / 0.731 | 0.827 / 0.828 |
| Tier: game level | 129 / 130 | 0.859 / 0.797 | 0.680 / 0.662 | 0.694 / 0.639 | 0.687 / 0.635 | 0.856 / 0.817 |
| Tier: season − verified postseason | 80 / 139 | 0.846 / 0.900 | 0.769 / 0.770 | 0.761 / 0.764 | 0.764 / 0.768 | 0.992 / 0.854 |
| Tier: season, no postseason | 53 / 65 | 0.847 / 0.809 | 0.692 / 0.650 | 0.649 / 0.590 | 0.741 / 0.575 | 0.979 / 0.727 |
| GP 1–3 | 28 / 35 | 0.612 / — | 0.611 / — | 0.583 / — | 0.566 / — | 0.960 / — |
| GP 4–6 | 34 / 56 | 0.942 / 0.740 | 0.760 / 0.696 | 0.774 / 0.604 | 0.808 / 0.687 | 1.141 / 0.881 |
| GP 7+ | 200 / 243 | 0.864 / 0.849 | 0.708 / 0.694 | 0.707 / 0.697 | 0.730 / 0.679 | 0.832 / 0.779 |

2024 GP 1–3 has no TE, so it has no S; its per-position errors are saved. Slice S values use the full-cohort scales and compare models within a slice, not slices with each other. Small cells (one 2023 RB with no history, one GP 1–3 RB) make some slice scores unstable. Realized GP only stratifies evaluation; it is never an input, and these slices do not establish any injury or experience effect.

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

## Development selection record

`report.json` → `selection_record` records each variant's configuration, settings, per-year seed-mean scores and per-seed durations. The **development champion is `boosted_tree_h3_destination`** (c2: 15 leaves, l2 = 10), by lowest R3 S among rate-output models. Its lead over the best neural and ridge models is not resolved by the intervals above. The athlete purge also showed that the best neural R3 condition was helped by held-out athletes' earlier seasons and the extra training rows they bring. Final-refit durations and the frozen test procedure are R5. Original predictions and the Phase 5 frozen contract are unchanged.

## Limits

- Intervals exclude selection and sequential-tuning uncertainty. Two development years cannot establish across-year generalization.
- Tree seeds have no effect (R3), so tree "seed means" are single fits.
- The R3 runner's two failure-accounting edge cases remain in `run_rates.py`, which is unchanged so that R3 verification still holds. They did not trigger. The R4 runner has its own failure path.
- GP supervision and slices are conditional on the label-qualified cohort (R2). There is no claim about availability or injury.
