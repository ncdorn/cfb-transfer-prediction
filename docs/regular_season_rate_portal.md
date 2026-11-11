# Destination portal-movement features (pre-R5)

**Status: frozen and run; `departures_only` is not adopted, in v1 or in the [rates-v2 rerun](#rerun-on-rates-v2-november-11-2026).** Drafted November 11, 2026, after the [workload-share ablation](regular_season_rate_usage.md), and before any portal-arm fit or output exists. The user settled the open design decisions the same day (see [decisions](#decisions-november-11-2026)). The rules are in [`config/regular_season_rates_portal.json`](../config/regular_season_rates_portal.json). It was frozen November 11 (config sha256 `05090ba32c80…`), before the first fit. The v1 run happens from the main checkout, because the R3 verification pins script hashes by path. 2025 is not evaluated.

This ablation adds destination roster turnover to the destination context. It reuses the share ablation's harness, decision variants, decision rule and bootstrap, so the results are comparable.

## Question

The destination vector describes the destination's prior-season offense (pass/rush volume and yards). It says nothing about who else is joining or leaving the player's position group. Does adding own-group [portal movement](portal_movement.md) at the destination lower the frozen score S?

## Arms

| Arm | Appended to the 6 destination fields (each with a mask) | Role |
| --- | --- | --- |
| baseline | nothing. Refit through the new runner and checked against R3 for an exact match per family | reference |
| departures_only | year-relative `departures` | **decision** |
| portal | year-relative `arrivals` (others in the group), `departures`, `departures_destination_unknown` | descriptive, never adopted |
| portal_raw | raw `arrivals`, `departures`, `departures_destination_unknown` | descriptive, never adopted |

- **Year-relative:** the value minus that outcome year's mean team count for the position group over FBS schools. The means come from all pre-cutoff portal entries, and a school with no record counts 0. This removes most of the calendar trend; see [year drift](#year-drift).
- **Exposure:** a departure needs only the portal-entry date, which is public before the cutoff. Arrivals and the destination-known/unknown split also depend on CFBD destination fields, which may have been recorded after August 1. `departures_only` is **less exposed, not clean**, because the snapshots were retrieved in October 2026 and withdrawn entries may have been edited or removed later ([limits](portal_movement.md#source-and-cutoff)).
- **Zeros:** the masks are always true for transfer rows, but a raw zero means "no qualifying portal record", not a verified roster count. Same-school rows get null, masked values, as the existing destination fields do.

## Data

- **Base:** `regular-season-rates-v1` (labels-v2). It has the same folds, partitions, cohorts and scales as R3/R4 and the share ablation.
- **Portal features:** `portal-movement-v2` `example_features.jsonl`, joined by `example_id` at load. There is no separate dataset directory. The loader checks:
  - the feature file's hash;
  - that the features and rates-v1 were built from the same retrospective-v1 source table (by hash);
  - that every non-reserved transfer row joins exactly one feature row;
  - that the only unmatched feature rows are reserved 2025 rows;
  - that each feature row's position group and outcome year match its rates row;
  - that the values are finite and fully observed;
  - that the features were built by the current `portal_movement.py` (by hash).
- **Re-entry rows:** 32 base transfer rows match a portal re-entry, where origin equals destination. They are kept so the cohort stays identical to R3. Only 11 are in the held-out rate-pair cohort, all in 2023. One 2024 held-out row has no complete rate pair, so it doesn't affect S. In transfer training there are 20 in the 2023 fold and 31 in the 2024 fold. The exclusion sensitivity is therefore effectively 2023-only and leaves training unchanged.

### Year drift

Per outcome year, over the transfer rows:

| Outcome year | Rows | Mean raw arrivals | Mean raw departures | Mean relative arrivals | Mean relative departures |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2021 | 147 | 0.61 | 1.71 | −0.11 | 0.13 |
| 2022 | 259 | 0.73 | 2.03 | −0.14 | 0.23 |
| 2023 | 342 | 1.11 | 2.09 | 0.09 | 0.32 |
| 2024 | 459 | 1.31 | 2.74 | −0.12 | 0.47 |
| 2025 | 592 | 1.98 | 3.41 | −0.02 | 0.59 |

Relative departures still rise a little, because transfer destinations lose more players than the average FBS school, and increasingly so. The report gives full distributions by year for every arm column.

## Implementation

- **Runner:** [`run_rates_portal.py`](../scripts/run_rates_portal.py) calls the unchanged R3 fit functions once per arm.
  - `RatePreprocessor` reads the whole destination vector, so arms differ only in their rows: rates-v1 with explicitly selected portal columns appended. They never take a prefix.
  - No frozen script is edited (`rate_models.py`, `run_rates.py` and the other hashed R3/R4 scripts), so the R3, R4, usage and GP-weighting verify checks still hold.
  - The loader checks rates-v1's width of 6 before appending.
- **Transforms:** destination moments are fitted on transfer training (or internal transfer training) and refit for every nested split, so held-out rows don't leak through them. Moments are pooled across positions, as for the existing fields; the position one-hot is already an input.
- **Pretraining:**
  - Same-school pretraining runs with context off, and only player and missing-history weights transfer to fine-tunes.
  - Each arm retrains its encoders, and the run fails unless every arm's pretraining checkpoint equals the baseline's byte for byte. This is checked after each arm, so a mismatch fails early. Preprocessor metadata is identical with context off, so this check is meaningful.
  - Pretraining is most of the compute. Retraining it per arm is the deliberate cost of that check.
- **Player-only variants:** they never read the destination vector, so they are **not refit**. This departs from the share suite, which refit all 18 variants because its fields entered history.

## Suite and evaluation

- **Decision variants:** `boosted_tree_h3_destination` (the R4 champion) and `gru_pretrained_h3_destination`.
- **Descriptive variants:** the other seven R3-selected destination-aware rate-output variants (ridge h1/h3, boosted tree h1, MLP h1/h3, GRU h3, pretrained MLP h3). They are reported, never adopted.
- **Configuration and seeds:** the R3-selected configuration index, with no grid search. Durations are reselected per arm with the R3 rules. Seeds 0/1/2.
- **Primary:** frozen S on the R3 held-out complete-rate-pair cohort with `all_accepted` scales. S is mean(S_2023, S_2024) of the seed means. For each variant and non-baseline arm, compare arm − baseline.
- **Intervals:** 1,000 paired cluster-bootstrap draws (seed 0), grouped by athlete and by destination school, with equal year/position cells and a minimum of 95% valid draws, as in R4.
- **Sensitivities:**
  - excluding numerator disagreement (as in R3);
  - excluding the re-entry rows (2023 only).
- **Secondary (descriptive):**
  - feature distributions by year;
  - S on held-out rows with raw arrivals = 0 versus > 0;
  - raw count/G and yards/G MAE by position and year;
  - seed standard deviation.
- **Deferred:** boosted-tree permutation importance of the new columns. `HistGradientBoostingRegressor` has no `feature_importances_`, so this would be a separate post hoc diagnostic.

## Decision rule

- **Adoption:** for a decision variant only, `departures_only` is adopted if all of these hold:
  - its S is lower than baseline;
  - both the athlete-grouped and destination-grouped 95% intervals of (departures_only − baseline) exclude zero;
  - the difference has the same sign in 2023 and 2024.
- **Otherwise** the baseline stays. `portal` and `portal_raw` are never adopted.
- **Champion:** the R4 champion stays unless an adopted decision variant has the lowest S among the R4 suite, using R4 selection-record scores with totals controls excluded. Exact ties keep the R4 champion.
- **Caveats:**
  - this is the second added-information ablation on the same development held-out rows, after the share ablation, with two pre-named tests here;
  - the R3 configurations were chosen for baseline inputs, which biases the comparison toward baseline;
  - the intervals exclude seed, selection and tuning uncertainty;
  - an adopted arm keeps its retrospective-exposure limit.

## Decisions (November 11, 2026)

The user chose the recommended options:
1. **Arm roles:** `departures_only` decides, because it is the less-exposed arm. `portal` is descriptive.
2. **Encoding:** year-relative counts, with raw counts as the descriptive `portal_raw` arm.
3. **Re-entry rows:** kept, with an exclusion sensitivity.
4. **Cross-group context** (for example QB arrivals for WR/TE): deferred. Destination-aware fits see only 406 (2023 fold) and 748 (2024 fold) transfer-training rows.

## Verification and compute

- **Tests** ([`test_rate_portal.py`](../tests/test_rate_portal.py), [`test_portal_movement.py`](../tests/test_portal_movement.py)):
  - each arm appends exactly its columns, and same-school rows get null masked values;
  - a missing join, an orphan non-reserved feature row or a wrong base width fails;
  - with context off, the preprocessor matches rates-v1 exactly;
  - pretraining checkpoints that differ across arms fail the run;
  - the year-relative values are correct.
- **Smoke check on real data** (no fits): all four arms build with destination widths 6/7/9/9 and identical partitions and scales, and all 1,207 non-reserved transfers join.
- **After the run (`verify`):**
  - reload every checkpoint and check its arm, destination width and duration;
  - reproduce predictions, scores and the report;
  - hash-check pretraining checkpoints and their links to fine-tunes.
- **Compute:**
  - **Estimate:** before training, R3 pilot timings × four arms with a 2× margin. The run fails if this exceeds the remaining development budget.
  - **Ledger:** `prior_run` is the share ablation's run, at a cumulative 0.917 h. Re-checked at freeze: no later run in any checkout.
  - **Failures:** a failed run records its hours.

## Before running

1. ~~Merge this branch to main.~~ Done (PR #4).
2. ~~Rebuild `portal-movement-v2` from the main checkout (`.venv/bin/python scripts/portal_movement.py`), so its manifest records the repository script path.~~ Done: `example_features.jsonl` sha256 `ffe798ec949e…`, 1,799 rows, 32 re-entry rows.
3. ~~Re-check `prior_run`, set `status` to `frozen` and record the config hash.~~ Done. The config's hash is also recorded in each run's `config_sha256`.
4. ~~Run `scripts/run_rates_portal.py run`, then `verify`.~~ Done; see [results](#results-november-11-2026).

## Results (November 11, 2026)

**Run.**
- **Inputs:** `portal-movement-v2` was rebuilt from the main checkout. `example_features.jsonl` has sha256 `ffe798ec949e…` and 1,799 rows.
- **Compute:** 0.131 CPU hours, against an estimate of 1.028 h with the 2× margin. The cumulative ledger stands at 1.049 h.
- **Checks:**
  - the baseline refit reproduced R3 exactly for all 9 variants (max rate difference 0);
  - all 24 pretraining checkpoint keys were byte-identical across the four arms;
  - verify reloaded all 184 fits and 96 pretraining checkpoints and reproduced the report.

**Outcome: not adopted.** `departures_only` raised S for both decision variants:

| Variant | Baseline S | departures_only S | Difference | 2023 / 2024 | Athlete 95% | Destination 95% |
| --- | ---: | ---: | ---: | --- | --- | --- |
| boosted_tree_h3_destination (R4 champion) | 0.6921 | 0.6994 | +0.0073 | +0.0106 / +0.0040 | [+0.0001, +0.0156] | [−0.0001, +0.0149] |
| gru_pretrained_h3_destination | 0.6989 | 0.7128 | +0.0140 | +0.0131 / +0.0148 | [+0.0055, +0.0225] | [+0.0057, +0.0214] |

- For both variants, the difference is positive in both years. For the pretrained GRU, both intervals exclude zero on the harmful side.
- The R4 champion stays.
- **Sensitivities:**
  - Excluding numerator disagreement, the differences are +0.0077 (boosted tree) and +0.0154 (GRU).
  - The re-entry exclusion touches only 11 held-out rate pairs, all in 2023. It moves the 2023 differences to +0.0106 (from +0.0106) and +0.0148 (from +0.0131).
  - For both decision variants, held-out rows with raw arrivals = 0 and with arrivals > 0 both worsen in both years.

**Descriptive arms and variants** (reported, never adopted):
- **Rows where S rose:** `departures_only` raised S for 7 of 9 variants, `portal` for 8 of 9 and `portal_raw` for 6 of 9.
- **Clearly worse** (both intervals above zero):
  - `gru_h3_destination` and `mlp_h1_destination` in every arm. The largest is `gru_h3_destination` with `departures_only`, at +0.0333;
  - `gru_pretrained_h3_destination` with `departures_only`;
  - `boosted_tree_h3_destination` with `portal` (+0.0171).
- **Rows where S fell:** these are ridge h1/h3 and boosted tree h1. Every decrease is ≤ 0.0018, with intervals that include zero.

Full tables are in `outputs/regular_season_rates/portal/summary.md` and `report.json` (git-ignored).

## Rerun on rates-v2 (November 11, 2026)

**This is a post hoc sensitivity check, not a pre-registered test.** The same contract was rerun on [rates-v2](regular_season_rate_v2_rerun.md) (labels-v3), after the v1 portal results and the rates-v2 R3/R4 results had been seen. The rules are in [`config/regular_season_rates_portal_v2.json`](../config/regular_season_rates_portal_v2.json) (sha256 `c5c41af530a5…`). It differs from v1 only in these things:
- the contract version and `declared`;
- the development config, run, verification and pilot, and the R4 report (all rates-v2);
- `prior_run`, which is the v1 portal run;
- `base_dataset`.

The decision variants are unchanged. On rates-v2, though, the R4 champion is `boosted_tree_h3_player` (0.6989), and `ridge_h3_destination` (0.7025) is the best destination variant. Neither decision variant could displace the champion even if adopted, so this rerun tests the feature, not the champion. The unchanged `decision_rule.caveat` refers to the share ablation, which ran on rates-v1 only. The v2 S values are on slightly different held-out rows from v1, so they are comparable in direction only.

**Run.**
- **Where:** run and verify were executed from the `athlete-stats-scraping-d36a97` worktree at `d0f6db0`, whose scripts are byte-identical to main's. The rates-v2 R3 run was made there, and the loader pins R3 script hashes by path. Verify needs that worktree too. Reproducing rates-v2 R3, R4 and this rerun therefore requires keeping the worktree at that absolute path, or recreating it there at `d0f6db0` with `data`, `outputs` and `.venv` symlinked to the main checkout.
  ```sh
  cd .claude/worktrees/athlete-stats-scraping-d36a97
  ../../../.venv/bin/python scripts/run_rates_portal.py verify \
    --config "$PWD/../../../config/regular_season_rates_portal_v2.json" --output-dir outputs/regular_season_rates/rates_v2/portal
  ```
  An earlier attempt from the main checkout failed this path check before any fit or output, so it recorded no hours.
- **Compute:** 0.117 CPU hours, against an estimate of 1.097 h with the 2× margin. `prior_run` is the v1 portal run (1.049 h), and no run came between the two. The cumulative ledger stands at 1.166 h.
- **Checks:**
  - the baseline refit reproduced rates-v2 R3 exactly for all 9 variants;
  - all 24 pretraining keys were identical across arms;
  - verify reloaded all 184 fits and 96 pretraining checkpoints and reproduced the report.

**Outcome: not adopted, same as v1.**

| Variant | Baseline S | departures_only S | Difference | 2023 / 2024 | Athlete 95% | Destination 95% |
| --- | ---: | ---: | ---: | --- | --- | --- |
| boosted_tree_h3_destination | 0.7190 | 0.7244 | +0.0055 | +0.0116 / −0.0006 | [−0.0031, +0.0131] | [−0.0019, +0.0131] |
| gru_pretrained_h3_destination | 0.7133 | 0.7153 | +0.0020 | +0.0017 / +0.0023 | [−0.0051, +0.0100] | [−0.0053, +0.0088] |

- Both differences are positive, and every interval includes zero. The harm seen in v1 is smaller here, and for the boosted tree it is confined to 2023.
- The rates-v2 R4 champion `boosted_tree_h3_player` stays. It is player-only and was not refit.
- **Sensitivities:** excluding numerator disagreement gives +0.0040 (boosted tree) and +0.0021 (GRU). The re-entry exclusion (11 held-out rate pairs, all in 2023) moves the 2023 differences to +0.0111 and +0.0025. The arrivals = 0 / arrivals > 0 subsets are mixed in sign, unlike v1: for example, the boosted tree's 2024 arrivals = 0 difference is −0.0041, and the GRU's 2023 arrivals > 0 difference is −0.0004.

**Descriptive arms and variants:**
- **Rows where S rose:** 7 of 9 for `departures_only`, 6 of 9 for `portal` and 6 of 9 for `portal_raw`.
- **Clearly worse** (both intervals above zero): `mlp_h1_destination` with `departures_only` (+0.0240, the largest) and with `portal` (+0.0154), and `gru_h3_destination` with `departures_only` (+0.0159).
- **Clearly better:** none. The largest decrease is `mlp_h3_destination` with `portal` (−0.0086). Only its destination interval excludes zero.

Full tables are in `outputs/regular_season_rates/rates_v2/portal/summary.md` and `report.json` (git-ignored).
