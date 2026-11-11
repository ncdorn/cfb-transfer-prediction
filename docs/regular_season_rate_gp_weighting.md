# GP-weighted rate training (pre-R5)

**Status: frozen and run November 10, 2026; negative result.** This is a pre-R5 experiment under the [per-game endpoint decision](regular_season_rate_plan.md#r5-freeze-the-revised-final-test-contract). The rules are in [`config/regular_season_rates_gp_weighting.json`](../config/regular_season_rates_gp_weighting.json), frozen before the first fit (sha256 `572be72e8132cdd19e545095e10c0cadc21cd3d51e6cedc572ecdce972c5cdb3`) after a pre-run code review and dry checks that read no weighted result. 2025 was not evaluated. Uniform training stays.

## Reproduce

```sh
.venv/bin/python scripts/run_rates_gp_weighting.py run
.venv/bin/python scripts/run_rates_gp_weighting.py verify
.venv/bin/python -m unittest tests.test_rate_gp_weighting -v
```

`scripts/run_rates_gp_weighting.py` copies R3's fitting functions with a weighting argument instead of editing them, so the R3 and R4 runs still verify. Outputs (ignored) go to `outputs/regular_season_rates/gp_weighting/`: `run.json`, `report.json`, `predictions.jsonl`, `checkpoints/`, `pretraining/`, `summary.md` and `verification.json`. **Verify** reloaded all 276 transfer checkpoints and reproduced their predictions and scores. It hash-checked and linked all 108 pretraining checkpoints and recomputed the report exactly.

**Compute:** 0.140 CPU hours against a 1.150-hour ceiling estimated before training with a 2× margin. The run chained from the random-split diagnostic run (0.522 h), so cumulative development use is 0.663 of 12 hours.

## Question

A per-game rate from one to three games is a noisy label, but R3 trains on every rate pair with equal weight. Does down-weighting low-GP labels in training lower the frozen score S?

## Treatment

| Weighting | Row weight on count/G and yards/G |
| --- | --- |
| uniform | 1, refit end to end through the weighted code path |
| sqrt_gp | sqrt(G) |
| gp | G |

- **G:** the training row's own accepted GP label. A held-out row's GP is never read.
- **Normalization:** weights are computed in every training partition (pretraining corpora, duration-train split, internal and outer transfer train). In each, they are normalized to mean exactly 1 per position. The run fails if a position has no rate pairs.
- **Neural and tabular use the same weights.** Neural rate terms become batch means of w × Huber. Ridge and boosted-tree rate regressors take `sample_weight`. The log1p GP target stays unweighted.
- **Pretrained variants** use the same weighting in pretraining and fine-tuning, so encoders are retrained.
- **The uniform arm is a refit, not a reuse of R3.** With `sample_weight = 1`, sklearn may not reproduce R3 exactly. The run reports, for each family, whether the uniform refit matches R3.
- **Scope:** each variant keeps its R3 configuration, with no grid search. Durations are reselected by the R3 rules. The R4 purge, order diagnostic and original-forecast comparison are out of scope.

## Evaluation and decision

- **Primary:** the frozen S on the R3 held-out cohort, with every rate pair weighted equally. Evaluation does not change; only training changes.
- **Decision variants:** `boosted_tree_h3_destination` (the R4 champion) and `gru_pretrained_h3_destination`. Every other R3-selected rate variant is reported but never adopted. That keeps the decision to four pre-named comparisons.
- **Adoption:** a weighting replaces uniform for a decision variant only if all three hold:
  - its S is lower;
  - both the athlete and destination 95% intervals exclude zero;
  - the difference has the same sign in 2023 and 2024.

  The R4 champion stays unless an adopted variant then has the lowest S.
- **Sensitivity:** S excluding numerator-disagreement rows, and S on realized GP ≥ 4 and ≥ 7 rate pairs. Realized GP is used for evaluation only.
- **Bias:** R3 chose each configuration for uniform training on these same held-out rows, so the comparison is biased toward uniform. The intervals also exclude seed, selection and tuning uncertainty.

## Results

**The uniform refit reproduced R3 exactly** for every variant and family (maximum absolute rate difference 0), so the uniform arm is the R3 model.

| Variant | uniform | sqrt_gp | gp |
| --- | ---: | ---: | ---: |
| boosted_tree_h3_destination (R4 champion) | **0.6921** | 0.7298 | 0.7428 |
| gru_pretrained_h3_destination | **0.6989** | 0.7176 | 0.7429 |
| Other 16 variants | best in every row | +0.008 to +0.027 | +0.020 to +0.050 |

Differences are weighted − uniform S; negative favors weighting. Intervals are athlete-grouped; destination grouping agrees.

| Decision comparison | Difference | 2023 / 2024 | Athlete 95% | GP ≥ 4 slice | GP ≥ 7 slice |
| --- | ---: | --- | --- | ---: | ---: |
| Boosted tree, sqrt_gp | +0.038 | +0.049 / +0.027 | [+0.019, +0.055] | +0.025 | +0.022 |
| Boosted tree, gp | +0.051 | +0.060 / +0.042 | [+0.029, +0.072] | +0.031 | +0.025 |
| GRU pretrained dest., sqrt_gp | +0.019 | +0.011 / +0.027 | [+0.007, +0.031] | +0.008 | −0.002 |
| GRU pretrained dest., gp | +0.044 | +0.026 / +0.063 | [+0.022, +0.064] | +0.023 | +0.002 |

- **No weighting qualifies**, so both decision variants keep uniform weights and the champion stays `boosted_tree_h3_destination`.
- **Point estimates are worse for every variant:** all 36 are positive. Intervals exclude zero for both decision variants and most others; they include zero for mlp_h1_player and gru_h3_player with sqrt_gp, gru_h3_player with gp (destination grouping), and mlp_pretrained_h3_player with sqrt_gp (athlete grouping). The only years favoring weighting are 2023 for three scratch player-only neural variants (−0.002 to −0.009), each reversed in 2024.
- **The harm persists at GP ≥ 4 but is mixed at GP ≥ 7.** On GP ≥ 4 rate pairs, 35 of 36 slice differences are positive (−0.001 to +0.031). On GP ≥ 7, 19 of 36 favor weighting (−0.020 to +0.025), including the GRU decision comparison with sqrt_gp (−0.002). The numerator-disagreement sensitivity agrees: +0.041 and +0.058 for the boosted tree, +0.025 and +0.053 for the GRU.
- **By position (boosted tree, gp):** yards/G MAE rises for QB (68.1 → 72.7 in 2023; 77.4 → 84.9 in 2024) and WR, is mixed for RB, and is flat or worse for TE.

One untested explanation: low-GP rates mostly come from backups with low usage. They are noisy, but they still carry information on usage level, and down-weighting them pulls forecasts toward starter-level rates.

## Limits

- R3 configurations were chosen for uniform training on these held-out rows, which biases the comparison toward uniform. The effect sizes here are larger than typical selection optimism, but the comparison is not fully neutral.
- Intervals exclude seed, selection and tuning uncertainty, and two development years cannot establish across-year generalization.
- Only a row-weight change was tested. Shrinking low-GP labels toward a prior, or modeling label noise, would be separate experiments.
