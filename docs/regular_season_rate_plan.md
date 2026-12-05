# Regular-season rates: revised implementation plan

**Current status (December 3, 2026):** the [R5 v2 contract](regular_season_rate_final_evaluation_v2.md) remains frozen. [Stage 5 predictions](regular_season_rate_stage5_predictions.md) were evaluated once after the [independent 2025 outcome audit](regular_season_rate_stage6_evaluation.md) passed all seven gates: 432 common rate pairs, five variants, unchanged models/predictions. Primary S=0.7000; secondary 0.7104; destination GRU/tree 0.6968/0.7057; persistence 0.8470. All declared paired intervals include zero. Remaining work is manuscript/figures/case studies and actual submission, not model selection or another test run.

Planned November 10, 2026. **Build and audit regular-season games played first; then repeat the model and pretraining comparisons; then compare with the original regular-season forecasts.** Completion is recorded below and in the configuration gates. The [planning configuration](../config/regular_season_rates.json) and [configuration guide](../config/README.md) define the new contract. An [offline R1 inventory](regular_season_participation.md) and the [R1 official participation labels](regular_season_participation_labels.md) are built and pass the frozen validation sample, and the [fold/position support check](regular_season_rate_support.md) passes. **R1 is closed:** its three gates passed November 10, 2026; the labels were revised to labels-v2 during R2, before any rate model was trained. **R2 is frozen:** the [rate dataset, executable configs and pilot](regular_season_rate_dataset.md). **R3 is complete:** the [development comparisons](regular_season_rate_development.md) ran November 10, 2026, with checkpoint verification. **R4 is complete:** [robustness and the original-forecast comparison](regular_season_rate_robustness.md) ran November 10, 2026, with verification. R5 was pending in that November record; the Stage 4 contract above now closes it. At that November checkpoint the reserved 2025 test remained unevaluated; the Stage 6 record above now contains its one-time rate evaluation.

The original Phases 1–5 remain completed **regular-season totals** experiments. Their configurations, datasets, archived predictions and frozen selection are historical references. The [full-season rate diagnostic](rate_outputs.md) motivates this revision but includes postseason, covers only transfer outcomes, and does not repeat the architecture/pretraining matrix. Its 11% improvement is against its own matched full-season totals-plus-games control, not the original forecasts. Neither its score nor the original 0.6256 is a directly comparable regular-season rate score.

## R1. Build the regular-season participation evidence table

**First implementation milestone. No model reruns before the audit passes.** Inventory cached sources and estimate additional requests before fetching; retain raw responses with URLs, retrieval times and hashes and respect the existing CFBD request budget. Investigate sources before choosing a collection method. Prefer reusable school/season participation reports over repeatedly downloading one record per player where equivalent evidence exists.

Cover both transfer outcomes and the same-school pretraining corpus, plus their player histories. Transfer development outcomes are 2021–2024; planned same-school outcomes are 2014–2024 and three-slot histories require sources back to 2011. Build an explicit player/school/year request inventory from the existing cohort rather than assuming every possible combination is needed. Older-season gaps must be reported; changing pretraining years or eligibility requires a documented dataset revision before model selection. Defer 2025 outcome construction/scoring to the final-test stage; 2024 data are needed for development labels and eventual final-refit inputs.

The evidence table must distinguish **appearance in a game** from recording passing/rushing/receiving statistics. A player can participate without any of those statistics, including on special teams. GP means games with any verified participation at that school, not starts, offensive snaps, games with a carry/reception/pass, games scheduled, or games missed through injury. A separate offensive-use denominator would define another task.

Audit candidate evidence in this order:

1. Official school/NCAA regular-season participation records or complete game participation lists, with exact athlete/school/season linkage and documented scope.
2. Published season GP with independently established horizon and reconciled postseason appearances. Subtract postseason only when both the original GP definition and the player's participation in every excluded game are verified.
3. Secondary provider GP only after auditing its identity, season coverage and definition against independent evidence. Agreement between fields copied from one provider is not independent verification.

Existing ESPN full-season data can guide reconciliation, but do not certify regular-season participation. The prior [exposure audit](player_exposure.md) documents inconsistent regular-season fields and a GP disagreement. Do not count CFBD stat-bearing games as appearances or divide regular-season totals by a full-season GP field. Sources with unresolved contradictions stay unknown; there is no automatic provider substitution.

For each player/school/year, retain:

- Stable source IDs and crosswalk evidence, original names, school, season, exact source paths/hashes and reported horizon.
- The completed regular-season game-ID set, per-game participation evidence where available, excluded postseason game IDs, reported GP, reconciled GP and verification tier.
- Regular-season count/yard values and their source/horizon, individual observation masks, and whether a zero is independently verified.
- Acceptance/exclusion reasons, conflicting claims and adjudication evidence. Preserve rejected claims alongside the accepted decision.

Reconcile the exact game set against the original regular-season totals contract. Explicitly audit conference championships, bowls/playoffs, rescheduled/canceled games, FCS opponents, shortened 2020 schedules, and multi-school seasons. A hard-coded 12-game cap or an endpoint named `regular` is insufficient. Conference championships enter only if they belong to the original numerator's verified regular-season game set; freeze a per-game classification manifest. If original totals have a horizon error, document it and version corrected labels while preserving the archived forecasts.

Aggregate official reports can establish GP without individual participation lists when their scope is independently verified. Do not claim game-level verification for those rows. Require integer GP between zero and the number of completed games in the accepted set. Reject duplicate games, identity collisions, impossible counts and unresolved scope mismatches loudly.

**Zero and missing cases:** absent stats, roster membership, and a missing participation list do not verify GP=0. Zero appearances require affirmative evidence or a complete, validated participation record establishing absence from every eligible game. GP=0 makes per-game rates undefined. GP>0 with verified zero production gives a valid zero rate. Missing GP masks both rates but need not erase a verified total or other bookkeeping. Do not infer injury from low GP, DNP or zero production.

**Acceptance gate:** publish coverage by year, position, transfer/same-school cohort, label status and source tier, plus source disagreements and exclusions. Independently audit a prespecified stratified sample including low-GP players, nonproducers, high-GP players, postseason teams and historical seasons. Freeze sample selection, required sample size, acceptable discrepancy/coverage thresholds and conflict resolution before candidate model errors are inspected. A discovered systematic source error requires review of affected records, not just sampled corrections. Report unavailable evidence honestly; never manufacture labels to meet coverage targets. The gate cannot pass until those criteria are recorded and met, and all required folds/positions have sufficient nondegenerate training and evaluation support.

**Deliverables:** a versioned participation table, source/game classification manifests, identity/conflict review, coverage and independent-validation report, and accepted-label hashes. Suggested ignored destination: `data/processed/regular_season_participation/`. Building this dataset is separate from claiming its reliability has been established.

## R2. Freeze a shared regular-season rate dataset and executable configs

For accepted regular-season appearances `G > 0`, calculate:

```text
count_per_game = matching_regular_season_count / G
yards_per_game = matching_regular_season_yards / G
```

QB count is attempts, RB count is carries, WR/TE count is receptions. Labels use realized historical GP; predictor features and forecast conversions cannot use outcome GP. An outcome label may be collected after its season. Historical features must still use only information available at that example's August 1 00:00 UTC cutoff. Preserve the existing retrospective destination/position limitations.

Retain all eligible events and masks, including unknown/zero-GP rows, for coverage, predictions and availability reporting. The primary rate benchmark uses a frozen common cohort with complete accepted count/yard rate pairs. GP supervision includes every independently verified GP label, including zero; if evidence supports only a selected positive-participation subset, report that conditional scope and do not claim unconditional availability or injury prediction. Assess whether the original label-qualified cohort excludes nonparticipants before making any broader claim.

Use the same ordered one/three-season fields and masks for flat and sequence models. Historical regular-season totals, GP and their matching rates may be included where verified; freeze this schema before comparing architectures. Do not carry postseason features from the exploratory ESPN experiment into the primary regular-season benchmark. Missing inputs never silently remove held-out rows. Pin a new dataset version, source hashes, fold memberships, cohort masks, transformations and evaluation scales; preserve `retrospective-v1` unchanged.

The neural outputs are count/game, yards/game and auxiliary GP. Start with masked Huber losses on position-standardized targets and weights **0.5, 0.5, 0.1**. Fit GP using `log1p(G)` to support verified zeros; invert with `expm1` and bound to zero and a horizon maximum specified using cutoff-valid scheduling rules, not realized outcome GP. Freeze those rules in the executable config. Evaluate GP in raw games. This replaces the exploratory diagnostic's positive-GP log link and requires fresh checkpoints.

Define the primary held-out rate score as:

```text
S_v = mean over positions p in {QB, RB, WR, TE} and targets t in {count/G, yards/G}
      [MAE(p, t, v on frozen complete-rate-pair cohort) / training_std(p, t)]
S_selection = mean(S_2023, S_2024), after averaging each model's seed errors
```

Evaluation scales use population standard deviations (`ddof=0`) of complete accepted rate pairs in the corresponding transfer-training partition; they are fixed across all models and are independent of pretraining transformations. Fail on absent positions, fewer than two training pairs, or nonpositive/nonfinite scales. Internal selection uses its own earlier transfer-training scales. Counts and yards, positions, and development years receive equal weight. Seeds are 0/1/2; report mean seed errors, not an averaged-prediction ensemble. Model choice, transfer early stopping and pretraining duration selection use **rates only**; GP errors are secondary.

Fit all feature and neural-target transformations inside each training boundary. Share permitted same-school training transformations between matched scratch/pretrained models; fit transfer-only context transformations on transfer training. Refit everything for nested splits and athlete purges. Same-school rate/GP labels must follow the identical horizon, evidence and masking rules. No existing totals or full-season pretraining checkpoint is a compatible substitute.

**Gate/deliverables:** frozen dataset/fold manifests, deterministic builder and focused tests, executable ordered search configs and pilot estimate. Test positive GP with zero production, undefined zero-GP rates, missing/conflicting labels, horizon reconciliation, exact joins, cutoff enforcement, fold leakage and train-only scales. Freeze the baseline estimation rules, source acceptance thresholds, shared GP converter and zero-prediction policy before R3. Retain the original compute ceilings, carry forward cumulative usage, and document any scope revision before exceeding them.

## R3. Repeat model and pretraining comparisons on rates

Run on 2023 and 2024 forward-validation folds, with the original temporal boundaries and seeds. All candidates share frozen held-out rate pairs and evaluation scales. Refit pretraining through 2022 for the 2023 fold, through 2023 for 2024; nested selection must stop before its own internal validation year.

| Comparison | Required rate-based rerun |
| --- | --- |
| Conventional baselines | Prior regular-season rate persistence, ridge, boosted trees; declare training-only estimates for missing histories |
| MLP history and context | Scratch one/three-season MLPs, player-only and destination-aware |
| Required matched matrix | Three-season MLP/GRU × scratch/same-school-pretrained × player-only/destination-aware: eight conditions |
| Output parameterization | Matched regular-season totals-plus-GP control; derive rates using predicted regular-season GP |

Use comparable capacities, identical history information and matched transfer search budgets for scratch/pretrained conditions. Predeclare ordered candidates; use the original three-candidate grids as the starting scope rather than declaring the totals winner optimal for rates. Train fresh player-only same-school encoders on rate/GP targets, transfer only encoder weights, reset destination/fusion/transfer heads and optimizer, then fine-tune end to end. Record pretraining size, observed-label counts, steps, durations and compute separately. GP auxiliary weight and prediction rules must match controlled neural comparisons.

Select durations chronologically within the permitted training partition, refit at fixed durations, and evaluate outer development folds. Checkpoint verification must reproduce predictions, masks and scores. Report each rate target's raw MAE/RMSE, position/year/seed errors, GP MAE on the declared observed-GP cohort, and coverage. Improved same-school validation accuracy alone does not establish transfer benefit.

## R4. Robustness, then comparison with original forecasts

First complete rate-based robustness: athlete- and destination-grouped paired intervals, per-year/position/history-depth slices, complete-input sensitivity, source-verification tiers, and prespecified low-GP slices (1–3, 4–6, 7+), with sample counts. Report verified GP=0 separately; it has no rate error. Refit the eight selected matrix conditions with held-out athletes purged from **both** transfer training and pretraining, including all preprocessing and nested splits. Include the GRU order diagnostic. GP is an exposure measure; these checks do not impose monotonic improvement with experience or establish an injury effect.

**After the rate model/pretraining reevaluation**, compare its forecasts with the original archived regular-season forecasts. Pin the original dataset/config/prediction hashes and frozen Phase 5 selection before comparison; verify archived predictions rather than refitting or retuning the original winner. Include original persistence and the matched neural reference where archived predictions are available.

- Use exactly the paired players, accepted regular-season label horizon and masks common to both sets of predictions. Report cohort retention and exclusions; results on this subset do not replace the original full-cohort score.
- For rate errors, convert original regular-season totals with a **shared preseason-predicted regular-season GP** model, fitted using permitted training data and internal splits. Freeze that predictor independently of which original/new model it favors. This is an augmented original forecast; the original model did not predict GP. Apply the same converter to the new totals control. Actual outcome GP cannot serve as its forecast denominator. A predicted zero makes this division undefined; R2 must specify a validated positive conversion forecast or a declared unsupported-comparison policy. Do not silently clamp to an epsilon or drop unfavorable rows.
- Also compare original totals directly with the new rate × predicted GP constructions on identical verified regular-season total labels. Report raw count/yard MAE/RMSE and, as a secondary historical reference, the original normalized-yards score using its original scales. Products of point forecasts are diagnostic totals, not generally expected season production. Report rate and total comparison cohorts separately if their support differs.
- Actual-GP normalization may appear only as an explicitly labeled retrospective/oracle diagnostic. It is not a preseason rate forecast or evidence of forecast improvement.
- Use paired grouped uncertainty and per-target/year errors for these comparisons. Never compare the new normalized rate score numerically with the old normalized totals score, or full-season rates with regular-season human projections. Any human comparison still requires the archived cutoff/horizon/coverage audit.

**Deliverables:** matched matrix and pretraining results, robustness report, original-forecast comparison with conversion lineage and paired support, and a new development selection record. Do not overwrite original predictions or silently promote a candidate from the exploratory full-season result.

## R5. Freeze the revised final-test contract

Freeze eligibility, source evidence rules, regular-season game classification, label masks, input schema, transformations, selected models, GP/conversion rules, seeds, durations, uncertainty procedures and original-reference hashes before any 2025 model scoring. Refit with transfer outcomes through 2024 and same-school outcomes through 2024 only; apply the frozen procedure once to 2025 after its participation labels pass the same audit. Report source/coverage failures without selecting new models from test errors.

**Endpoint decision (November 10, 2026, after R4):** regular-season production per game (count/G and yards/G) is the **sole primary endpoint**; the model does not need to forecast availability. A season-total display is the fixed transform **rate × 12**: a 12-game pace at the player's per-game usage, not a forecast of realized totals or games played. It is a constant rescaling, so it ranks models exactly as S does and is not separately scored. The season-total display rule is ×12; the original-forecast rate conversion (R4: original totals ÷ shared predicted GP) is unchanged. GP heads and the shared GP converter stay secondary diagnostics and never select models. The R4 totals-space comparisons and the [post hoc GP-stratified diagnostic](regular_season_rate_robustness.md#post-hoc-totals-error-by-realized-games-played) remain historical, not endpoints. Stated limits: GP counts any appearance, not starts, so depth-chart usage stays in the target; some players exceed 12 regular-season games (labels-v2 has 950 accepted labels with GP = 13 and 4 with GP = 14); rates exist only for players with at least one verified game, so forecasts are conditional on playing. A pre-R5 [GP-weighted training experiment](regular_season_rate_gp_weighting.md) was frozen and run on the development folds: weighting by sqrt(G) or G worsened every variant's point estimate, with intervals excluding zero for both decision variants, so uniform training stays. A pre-R5 [prior-season workload-share ablation](regular_season_rate_usage.md) was frozen and run: it lowered S for 15 of 18 variants, but for neither decision variant did both intervals exclude zero, so it is not adopted and the R4 champion stays. A pre-R5 [GRU fine-tuning search](regular_season_rate_gru_tuning.md) on rates-v2 adopted an encoder learning-rate multiplier with stronger weight decay for both pretrained GRUs (−0.013 and −0.012 S, both intervals excluding zero); under its rule the champion becomes `gru_pretrained_h3_player` (0.6978), a near-tie with the [rates-v2](regular_season_rate_v2_rerun.md) R4 champion `boosted_tree_h3_player` (0.6989) after a 12-versus-3 candidate search.

The original Phase 5 frozen contract remains the archived totals reference. Its old instruction to proceed immediately to Phase 6 is superseded by R1–R5. The final report must distinguish original totals results, exploratory full-season rates and the new regular-season rate benchmark, including any negative results and participation-selection limits.
