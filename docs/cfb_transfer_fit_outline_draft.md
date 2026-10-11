# College Football Transfer Fit: Project Outline

## Goal

Predict a transfer player's **first-season opportunity and production** at a destination using prior-season information at an August 1 preseason cutoff. The first benchmark is a retrospective preseason analysis because CFBD does not timestamp when the destination became known. Opportunity labels currently cover QB pass attempts and RB carries. WR/TE receptions measure production. Playing time remains an extension requiring another verified source. The central research question is whether destination context improves forecasts beyond player history. A second question is whether learned player and team representations improve on strong models built from conventional features.

This is a working plan for the student and Codex's **CS230 final project**. The course deliverable requires substantive neural-network training: a player-only MLP, a destination-aware MLP, and a two-encoder player–destination model with controlled ablations. A defensible dataset and strong tabular baselines support those experiments. A destination-comparison tool and paper can follow later. All claims are **predictive, not causal**: a forecast for another school does not measure what would have happened had the player chosen it.

## Prediction task and scope

One example is a player transferring from an origin school to a destination for a specified outcome season. Features must have been available at a defined prediction cutoff; labels come from the player's first season at the destination.

- **Initial cohort:** FBS-to-FBS QB/RB/WR/TE transfers in 2021–2025. The audit found 2,366 candidate events, 1,998 provisional same-ID roster links, and 1,983 linked, labeled events before the cutoff. These are transfer events, not unique athletes. Review linkage and position changes before freezing eligibility. Propose pooling positions with position-specific output heads to share information across the small cohorts.
- **Prediction cutoff:** August 1 at 00:00 UTC of the outcome year. Exclude two linked, labeled 2025 WR events whose portal entry dates fall on or after the cutoff. Use prior-season statistics, never outcome-season rosters or game boxes as features. Destination knowledge by the cutoff remains unverified, so label the benchmark retrospective. A prospective claim requires dated destination evidence for every included event.
- **Opportunity outcomes:** QB pass attempts and RB carries. CFBD does not yet provide verified snaps, starts, appearances, or WR/TE targets for this benchmark. Defer playing-time forecasts and injury-adjusted rates until a reliable source supports them.
- **Production outcomes:** QB passing yards, RB rushing yards, and WR/TE receptions and receiving yards. Predict first-destination-season regular-season totals. Use observed season values or zeros verified through complete, reconciling game boxes. Keep unknown labels masked.
- **Secondary outcomes:** Efficiency per opportunity (for example, a verified PPA measure) and participation may help explain the primary outcomes, but are not required for the first course benchmark. Efficiency is undefined without qualifying opportunities; missing statistics are not automatically zero.
- **Modeling choice:** Predict each available opportunity measure and production directly. Use separate output heads for labels with different units and mask genuinely unavailable labels during training. Test an opportunity × efficiency decomposition only if the labels and sample size justify it; multiplying separate average forecasts does not generally recover expected production.

## Model inputs and outputs

For transfer player `p`, destination `d`, and prediction cutoff `t`:

- `x_player`: a fixed-length vector of pre-cutoff player history, experience, recruiting, origin context, and missingness flags.
- `x_destination`: a fixed-length vector **derived from pre-cutoff CFBD records**. Candidate entries are run/pass mix and play volume from team stats (style proxies), a prior or cutoff-valid team rating (strength proxy), counts or prior usage of returning players at the position (competition proxy), a known head-coach identity/change indicator, and missingness flags. If reliable rosters exist, `R_destination` is a variable-length matrix with one row per eligible roster player.
- `y`: the observed outcome vector. For the audited QB task it contains `[pass attempts, passing yards]`. RB uses `[carries, rushing yards]`, and WR/TE use `[receptions, receiving yards]`. Other positions use their own documented labels and units.

These destination entries are observed statistics or simple summaries, not CFBD fields labeled "style" or "fit." An encoder can learn a compact representation from them; it cannot recover unavailable facts. CFBD documents historical [team stats](https://api.collegefootballdata.com/api/stats), [ratings](https://api.collegefootballdata.com/api/ratings), [rosters](https://api.collegefootballdata.com/api/teams), and [head-coach records](https://api.collegefootballdata.com/api/coaches). Coordinator identity or scheme should be omitted unless a separate, reliable source is added. In particular, a roster labeled with an outcome season must not be assumed to represent the roster at an earlier transfer date.

The player-only MLP maps `x_player` to predicted `y`. The destination-aware MLP maps the concatenated vectors `[x_player, x_destination]` to predicted `y`. The main two-encoder model learns a player representation and a time-varying destination representation from those same audited inputs, combines them, and predicts the same `y`. Use the same output heads and loss definitions across neural comparisons. Use masked Huber losses for counts and totals, with target scaling fit within each training fold and position-specific output heads. Keep the same target definitions and loss weights across neural comparisons. Compare pooled learning with separate position models where sample size permits. Use small networks, weight decay, and early stopping. Choose the training duration within the training years, then freeze it for the held-out validation season and final refit. No role-classification head is justified by the current labels.

## Research design

Compare models on the **same players, outcomes, cutoffs, and held-out seasons**. Train the player-only and destination-aware MLPs as required neural baselines. Compare destination information in both neural and tabular models, then test the two-encoder model against a destination-aware MLP and a strong context-aware tabular model. Sequence encoders, roster pooling, and pretraining are optional extensions; neural training itself is not optional.

Use rolling forward validation: train on 2021–2022 and validate on 2023 (473/362 labeled events), then train on 2021–2023 and validate on 2024 (835/510). Compare each model on the same transfers within each fold. Report both fold results and predeclare how they select model settings, such as equal-weight mean MAE across validation seasons for each target. Tune a small, fixed search space. After fixing eligibility, inputs, architecture, and training duration, refit on 2021–2024 (1,345 labeled events) and evaluate once on 2025 (638). These counts precede final linkage/position review and feature eligibility decisions. Dataset auditing has examined 2025 labels, but model selection must not use 2025 performance.

Fit imputation, scaling, feature selection, and all representation learning within each training fold. Retain missingness indicators and never fill missing history with an assumed production zero. Internal early-stopping splits must respect time and remain inside the training fold. Report MAE and RMSE separately by position and target, with paired differences between models. Keep unlike units separate.

Robustness improvements are proposed experiments, not observed gains:

- **Year sensitivity:** Report both forward-validation years separately. Optional leave-one-year-out analysis on 2021–2024 can diagnose dependence on a particular season, but mixes earlier and later training years and does not estimate future-season forecasting. Keep 2025 outside this experiment.
- **Repeated-player sensitivity:** Retain the main chronological benchmark, which allows earlier history of a returning transfer. Separately evaluate only held-out athletes absent from training, and optionally retrain with held-out athlete IDs purged from training. Refit preprocessing in any purged experiment.
- **Dependence and uncertainty:** Compute paired error intervals with athlete-group resampling, plus a destination-team grouping sensitivity. With few years, treat year variation descriptively rather than claiming precise across-season confidence. Report several fixed neural seeds separately from sampling uncertainty.
- **Data sensitivity:** Compare feature imputation with a matched complete-input subset, review position changes, and report linkage loss and label status by year/position. Distinguish zero production from unknown participation.
- **Capacity and sample size:** Use learning curves and pooled-versus-separate position comparisons to assess whether more data or a smaller model would help. Cross-validation improves selection and evaluation but creates no additional independent examples.

## Audited dataset sizes (2026-10-08)

Source: [Phase 0 audit](phase0_data_audit.md) and the local row-level report `outputs/phase0_final_check.json`. Portal year maps provisionally to same-year outcomes. Position follows the portal record pending review.

| Position | Candidates | Linked | Observed pair | Verified zero pair | Unknown linked | Labeled before cutoff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| QB | 503 | 430 | 339 | 89 | 2 | 428 |
| RB | 493 | 407 | 368 | 39 | 0 | 407 |
| WR | 1,017 | 855 | 717 | 131 | 7 | 846 |
| TE | 353 | 306 | 236 | 66 | 4 | 302 |
| **Total** | **2,366** | **1,998** | **1,660** | **325** | **13** | **1,983** |

Observed plus verified zero pairs yield 1,985 labeled linked events before excluding the two late 2025 WR events. The broad all-position FBS-to-FBS portal probe contains 6,883 candidates and 5,682 provisional links, which are a different scope from this offensive-position benchmark.

| Outcome year | QB | RB | WR | TE | Labeled before cutoff | Complete audited player + team inputs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021 | 36 | 47 | 84 | 15 | 182 | 132 |
| 2022 | 76 | 62 | 124 | 29 | 291 | 231 |
| 2023 | 78 | 70 | 154 | 60 | 362 | 291 |
| 2024 | 117 | 104 | 206 | 83 | 510 | 390 |
| 2025 | 121 | 124 | 278 | 115 | 638 | 476 |
| **Total** | **428** | **407** | **846** | **302** | **1,983** | **1,520** |

Complete audited inputs mean the prior player count/yard pair and all four prior destination passing/rushing fields. This does not certify optional recruiting, coaching, ratings, or roster features. The 2021–2023 training cohort has 835 labeled events but only 654 with these complete inputs, including just 104 labeled TEs. Final model-specific counts may decrease after eligibility review.

Remaining audit issues: 368 unresolved identities, 77 linked destination-position disagreements, and 13 unknown linked target pairs. The 268 athlete IDs appearing in multiple outcome years cover 553 linked events. Under the original 2021–2023/2024/2025 split, 81 validation rows and 150 test rows have an earlier record for the same athlete. Recompute overlap for every proposed fold and report it.

## Phases

### 1. Finalize the audited cohort and feature contract

**Status:** CFBD extraction and label reconciliation completed on 2026-10-08. Cohort freeze remains pending linkage, position, and cutoff review.

**Why:** Convert the audited data into a reproducible retrospective preseason benchmark.

- **Inputs:** CFBD portal records, rosters, player statistics, usage/PPA, team statistics and ratings, recruiting, and head-coach records where available; current documentation and small sample responses.
- **Decisions:** Freeze the August 1 cutoff and audited target pairs. Review ambiguous identities, position changes, and the season convention. Exclude late entries and mask unresolved targets. Start with prior player count/yard fields and the four audited prior team fields. Establish train-only feature imputation and flags. Document retrospective destination timing. Gate optional inputs on coverage and cutoff evidence.
- **Outputs:** A problem specification, data dictionary, linkage review, cohort and missingness report, and a reproducible dataset pipeline with source and cutoff provenance.
- **Success measure:** A defensible cohort with documented identity resolution, label coverage, and temporal limits. Ambiguous player matches remain unresolved rather than being forced into the dataset. If too few usable examples remain for neural training, broaden the audited cohort or revise the task promptly.

### 2. Establish player-only forecasts

**Why:** Player history is the benchmark that destination context must improve.

- **Inputs:** Audited prior player count/yard history, portal position, and missingness flags. Add experience or recruiting only after verifying coverage and cutoff availability.
- **Models and decisions:** Train a required player-only MLP alongside a persistence forecast, regularized tabular model, and gradient-boosted tree. All map `x_player` to the same audited outcome vector. Use both rolling validation folds and a small fixed tuning budget. Start with a compact pooled MLP with position-specific heads, compare separate-position fits, and report per-target MAE/RMSE. Record training duration, seeds, and learning curves before the final test.
- **Outputs:** Frozen splits, trained MLP checkpoint and learning curves, out-of-sample predictions, benchmark table, and error analysis.
- **Success measure:** A reproducible trained neural baseline and credible conventional baselines with clear sample counts and error profiles.

### 3. Measure the value of destination context

**Why:** This is the primary research test: does the destination add useful predictive information?

- **Inputs:** The Phase 2 player features plus prior destination net passing yards, pass attempts, rushing yards, and rushing attempts. Derive run/pass mix and volume from those fields. Ratings, position-room snapshots, and coaching features remain conditional extensions requiring cutoff evidence.
- **Models and decisions:** Train a required destination-aware MLP on `[x_player, x_destination]` and add the same destination information to the strongest tabular baseline. Keep architecture and training budget comparable to the player-only MLP. Compare simple, interpretable CFBD-derived features before testing learned representations. Exclude the focal transfer and later information from destination features.
- **Outputs:** Trained destination-aware MLP, matched player-only and context-aware predictions, feature ablations, and paired error differences with uncertainty.
- **Success measure:** A defensible estimate of the incremental predictive value of destination context. A null result is informative if data quality, power, and baseline strength are examined.

### 4. Test learned player and destination representations

**Why:** Determine whether model structure improves forecasts beyond strong handcrafted features.

- **Inputs:** The same audited player and team vectors used in Phase 3. Keep roster and sequence inputs conditional on reliable historical coverage.
- **Models and decisions:** Train a required two-encoder model: a player encoder transforms `x_player`, a shared destination encoder transforms `x_destination`, and a fusion network predicts the audited outcomes. Use compact encoders, position-specific regression heads, and the same scaled Huber losses as the MLP baselines. Compare parameter budgets and pooled versus separate position learning. Use documented loss weights and missing-label masks. Add a player-history sequence encoder or roster set pooling only if the audit supports them. Ablate the destination branch, representation design, and joint versus separate outcome models; use school-ID embeddings only as a controlled ablation.
- **Outputs:** Trained checkpoints, learning curves, architecture and loss settings, matched benchmark and ablation tables, and representation diagnostics.
- **Success measure:** A defensible estimate of what the learned representations add beyond the destination-aware MLP and tabular model, including a clear negative result if they do not improve prediction.

### 5. Validate, interpret, and report

**Why:** A useful result must hold beyond one aggregate score and communicate its limits.

- **Inputs:** Frozen test predictions, model versions, cohort metadata, and feature provenance.
- **Analyses and decisions:** Freeze choices from 2023/2024 forward validation, refit on 2021–2024, and evaluate once on 2025. Report position/target MAE and RMSE, paired model differences, grouped uncertainty, seed variation, unseen-player and complete-input sensitivities, zero-production cases, and out-of-support programs. Keep optional leave-one-year-out analysis within development years. Distinguish information gains from architecture gains and predictive association from causal effects.
- **Outputs:** Final results and uncertainty tables, case studies, limitations, reproducibility instructions, and a course report.
- **Success measure:** The primary and representation questions have answers supported by matched comparisons and honest uncertainty, whether results are positive or negative.

### Optional: destination scoring and demo

After the course project, a scoring tool could project a player across eligible destination snapshots and show predicted playing time, ball opportunity, production, uncertainty, and support wherever those labels were validated. A later demo could also compare portal players for one team. These are **destination-conditioned projections**, not claims about recruiting feasibility, marginal team value, or the causal effect of choosing a school.

## Next milestone

Close the remaining cohort review and freeze the retrospective preseason dataset with the audited target pairs, per-fold counts, and train-only preprocessing. Then train the player-only baselines on both rolling folds. Phases 2–5 remain planned, with no trained-model results yet. Defer playing-time/injury models and richer roster or sequence encoders until verified labels and historical inputs support them.

## Non-negotiable research safeguards

- Preserve original source data and record retrieval time, season, cutoff, definitions, and transformations.
- Do not treat missing statistics as verified zero participation or train on information unavailable at the cutoff.
- Keep the focal player out of destination roster context; prevent future outcomes from entering preprocessing or pretraining.
- Report matched model comparisons, position and season counts, and uncertainty; do not present hypothetical numbers as results.
- Recheck CFBD definitions, access terms, and related literature before making API, novelty, or publication claims.

CS230's [project criteria](https://cs230.stanford.edu/project/) evaluate technical quality, significance, and novelty and require substantive deep learning training. The final report should make the trained models, architecture choices, experimental comparisons, and lessons from negative as well as positive results clear.
