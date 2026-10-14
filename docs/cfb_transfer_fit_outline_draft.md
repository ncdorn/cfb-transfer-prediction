# College Football Transfer Fit: Project Outline

## Goal

Predict a transfer player's **first-season opportunity and production** at a destination using prior-season information at an August 1 preseason cutoff. The first benchmark is a retrospective preseason analysis because CFBD does not timestamp when the destination became known. Opportunity labels currently cover QB pass attempts and RB carries. WR/TE receptions measure production. Playing time remains an extension requiring another verified source. The central research question is whether destination context improves forecasts beyond player history. The two required method contributions are **pretraining on same-school player transitions, then fine-tuning on transfers**, and **sequence modeling of pre-cutoff player histories**. We will test whether each improves forecasts beyond strong tabular and neural baselines, separately and together.

This is a working plan for the student and Codex's **CS230 final project**. The course deliverable requires substantive neural-network training: player-only and destination-aware MLP baselines, a compact player-history sequence encoder paired with a destination encoder, and controlled scratch-versus-pretrained comparisons. Destination-roster set/attention encoding is future work if time and reliable dated rosters permit. A defensible dataset and strong tabular baselines support those experiments. A destination-comparison tool and paper can follow later. All claims are **predictive, not causal**: a forecast for another school does not measure what would have happened had the player chosen it.

## Planned contributions

1. **Same-school pretraining:** Train our own network to predict next-season opportunity and production for players observed at the same school in consecutive seasons, then fine-tune on transfer outcomes. This expands supervised representation learning beyond the small transfer cohort. Measure transfer-task gains against the identical architecture trained from scratch; do not assume that same-school production dynamics transfer successfully.
2. **Player-history sequence modeling:** Start with a small GRU over up to three prior seasons, including missingness and season-gap information. Compare it with an MLP using the same history fields, so gains cannot be attributed only to more input data. Season-level sequences are the required scope; game-level histories and transformers are later extensions.
3. **Future work only:** A destination-roster set or attention encoder could represent competition for opportunities, but requires reliable roster membership as of the prediction cutoff. It is outside the required course deliverable.

These are proposed empirical contributions, not established improvements or claims of being first in the literature. The report should distinguish the value of additional pretraining data, temporal architecture, and destination context, and assess related work before claiming novelty.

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

- `x_player`: a fixed-length vector of pre-cutoff player history, experience, recruiting, origin context, and missingness flags. Keep the audited one-season vector as a baseline; also build a matched-history vector containing the same fields as the sequence model.
- `H_player`: an ordered sequence of up to three seasons ending in the year before the outcome season. Each timestep contains the position-appropriate count/yard fields, observed-value masks, prior-team context where audited, and relative season/gap information. Distinguish padding from an unobserved season and from verified zero production; never add post-cutoff data to complete a sequence.
- `x_destination`: a fixed-length vector **derived from pre-cutoff CFBD records**. Candidate entries are run/pass mix and play volume from team stats (style proxies), a prior or cutoff-valid team rating (strength proxy), counts or prior usage of returning players at the position (competition proxy), a known head-coach identity/change indicator, and missingness flags. For future roster work only, `R_destination` would be a variable-length matrix with one row per eligible roster player, supported by dated membership evidence.
- `y`: the observed outcome vector. For the audited QB task it contains `[pass attempts, passing yards]`. RB uses `[carries, rushing yards]`, and WR/TE use `[receptions, receiving yards]`. Other positions use their own documented labels and units.

These destination entries are observed statistics or simple summaries, not CFBD fields labeled "style" or "fit." An encoder can learn a compact representation from them; it cannot recover unavailable facts. CFBD documents historical [team stats](https://api.collegefootballdata.com/api/stats), [ratings](https://api.collegefootballdata.com/api/ratings), [rosters](https://api.collegefootballdata.com/api/teams), and [head-coach records](https://api.collegefootballdata.com/api/coaches). Coordinator identity or scheme should be omitted unless a separate, reliable source is added. In particular, a roster labeled with an outcome season must not be assumed to represent the roster at an earlier transfer date.

The player-only MLP maps `x_player` to predicted `y`; the destination-aware MLP uses `[x_player, x_destination]`. The main two-encoder model uses a compact GRU to transform `H_player`, a small MLP to transform `x_destination`, and a fusion network with position-specific regression heads. Start with one GRU layer and a small hidden-state size; choose capacity within the development folds. A player with one observed season still has a valid sequence. For completely missing histories, use an explicit missing-history representation learned on training data and report that subgroup separately.

Pretrain the player encoder and player-only regression heads on same-school next-season outcomes with the same history schema and target definitions. For transfer fine-tuning, initialize the player encoder from that checkpoint, initialize the destination/fusion branches and transfer heads afresh, and fine-tune end to end with a small validation-selected learning rate. Pretrain a matched-history MLP in the same way for the controlled comparison. Fit feature and target scaling on the fold's pretraining training partition and reuse it across that fold's scratch and pretrained neural comparisons; fit any transfer-only preprocessing on transfer training rows. Never fit transformations on held-out outcomes.

Use the same masked Huber loss definitions, documented weights, and position-specific target heads across neural comparisons. Keep counts and yards distinct. Use small networks, weight decay, and early stopping. Choose pretraining and fine-tuning durations with internal chronological splits inside each training fold, then freeze those durations for the outer validation season and final refit. No role-classification head is justified by the current labels.

## Research design

Compare models on the **same players, outcomes, cutoffs, and held-out seasons**. First establish the one-season MLP and tabular baselines and measure destination context. Then run the following required matched-history experiment; all four models use the same history fields, destination features, target masks, transfer splits, and fine-tuning search budget.

| Player encoder | Transfer training from scratch | Same-school pretraining, then transfer fine-tuning |
| --- | --- | --- |
| MLP over flattened three-season history | Required | Required |
| GRU over ordered three-season history | Required | Required; main model |

Compare columns within each architecture to isolate pretraining, and rows within each initialization condition to assess sequence architecture. Use comparable parameter counts and report pretraining data size, optimizer steps, and compute separately from fine-tuning. Include a destination-branch ablation and an order-permutation diagnostic for the GRU on the subset with at least two observed seasons. Flat-history baselines must retain season order and masks. Separate-position networks, school-ID embeddings, and alternative encoders are optional after these comparisons.

Use rolling forward validation: train on 2021–2022 and validate on 2023 (473/362 labeled events), then train on 2021–2023 and validate on 2024 (835/510). Compare each model on the same transfers within each fold and select settings with the primary score below. Tune a small, fixed search space. After fixing eligibility, inputs, architecture, and training duration, refit on 2021–2024 (1,345 labeled events) and evaluate once on 2025 (638). These counts precede final linkage/position review and feature eligibility decisions. Dataset auditing has examined 2025 labels, but model selection must not use 2025 performance.

### Primary score and model selection

The primary endpoint is **position-balanced normalized yards MAE**. For held-out season `v`, define:

```text
S_v = (1/4) * sum over p in {QB, RB, WR, TE} [MAE_yards(p, v) / s(p, v)]
S_selection = (S_2023 + S_2024) / 2
```

QB uses passing yards, RB rushing yards, and WR/TE receiving yards. `s(p, v)` is the population standard deviation (`ddof=0`) of verified yards labels for position `p` in that fold's transfer-training cohort. Fit these evaluation scales once per fold, independently of each model's feature availability and pretraining corpus, and share them across every comparison. They are distinct from the feature/target scaling used for neural training. Freeze the eligible held-out rows and label masks across models; missing input features must not silently remove evaluation rows. Fail if a position has no evaluation labels, fewer than two training labels, or a nonpositive/nonfinite scale; revise and document the evaluation contract before training rather than adding an epsilon or dropping that position.

Lower scores are better. Positions and validation seasons receive equal weight, regardless of cohort size. For stochastic models, average each configuration's scores over fixed seeds `0`, `1`, and `2` before selection; report seed variation separately. Freeze configuration order before experiments and resolve exact score ties by that order, with simpler configurations listed first. Apply the same yards-only criterion to transfer-model selection and internal transfer early stopping; internal splits estimate scales from their own earlier training partition. The count-and-yard masked Huber training objective remains unchanged.

For the final 2025 evaluation, compute `S_2025` with shared scales estimated from verified 2021–2024 transfer-training yards labels. Report paired score differences for destination context, sequence architecture, and pretraining; a negative `S_model - S_reference` favors the model. Estimate intervals by repeatedly resampling athletes, keeping each athlete's records together and holding evaluation scales fixed. These intervals describe sampling uncertainty, not model-selection uncertainty. Retain raw yards MAE/RMSE by position and pass-attempt, carry, and reception MAE/RMSE as secondary outcomes; counts do not enter the primary score. An aggregate gain can hide a position-specific regression, so report all component errors. A null or negative result remains a valid research outcome.

### Temporal boundaries and robustness

**Pretraining obeys the same temporal boundary:** for 2023 validation use same-school outcome seasons no later than 2022; for 2024 validation no later than 2023; for the final 2025 test no later than 2024. Every pretraining example uses only history before its own August 1 cutoff. Never pretrain on 2025 outcomes or the outer validation season, even for non-transfer players. Outcome-season rosters may establish same-school labels, but never supply predictor features. Deduplicate athlete/school/outcome-year examples and exclude transitions that conflict with known transfer records.

Fit imputation, scaling, feature selection, and all representation learning within each training fold. Retain missingness indicators and never fill missing history with an assumed production zero. Internal early-stopping splits must respect time and remain inside the training fold. Report MAE and RMSE separately by position and target, with paired differences between models. Keep unlike units separate.

Robustness improvements are proposed experiments, not observed gains:

- **Year sensitivity:** Report both forward-validation years separately. Optional leave-one-year-out analysis on 2021–2024 can diagnose dependence on a particular season, but mixes earlier and later training years and does not estimate future-season forecasting. Keep 2025 outside this experiment.
- **Repeated-player sensitivity:** Retain the main chronological benchmark, which allows earlier history of a returning transfer. Separately evaluate only held-out athletes absent from training, and optionally retrain with held-out athlete IDs purged from training. Count overlap with both transfer training and pretraining. In any athlete-purged experiment, remove held-out athletes from both datasets and refit preprocessing and pretraining; evaluating a pretrained model on those athletes alone is not an unseen-player test.
- **Dependence and uncertainty:** Compute paired error intervals with athlete-group resampling, plus a destination-team grouping sensitivity. With few years, treat year variation descriptively rather than claiming precise across-season confidence. Report several fixed neural seeds separately from sampling uncertainty.
- **Data sensitivity:** Compare feature imputation with a matched complete-input subset, review position changes, and report linkage loss and label status by year/position. Distinguish zero production from unknown participation.
- **History depth and domain shift:** Report counts and errors for zero, one, and two-or-more observed history seasons. Compare same-school and transfer target distributions, positions, and seasons; report pretraining learning curves and a recent-season-only pretraining sensitivity if time permits. Do not infer transfer benefit from same-school validation accuracy.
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

## Data requirements for the required contributions

The transfer audit verifies one prior season and transfer labels. The same-school audit below now counts internally linked transitions and up to three observed history seasons; transfer-specific multi-season coverage and final training eligibility still require review. CFBD documents [player-season statistics and rosters from 2004, and portal records from 2021](https://api.collegefootballdata.com/data-availability) (checked October 11, 2026). Listed ranges do not guarantee complete fields, historical field timing, or stable linkage; observed-label counts below still require final training-eligibility review.

| Data product | Required records and joins | Acceptance evidence |
| --- | --- | --- |
| Transfer histories | For 2021–2025 outcomes, retrieve 2018–2024 regular-season passing/rushing/receiving stats and corresponding prior-season rosters; join by audited athlete ID, school, and season | Per-position/year counts with zero, one, two, or three observed seasons; duplicate-ID and position-change review; explicit value, observation, and padding masks |
| Same-school transitions | Audited 2021–2022 pilot outcomes using consecutive-season rosters and matching player stats; require the same athlete ID at the same FBS school in both seasons, with no conflicting school/portal evidence | Counts by position, outcome year, label status, history depth, and exclusion reason; sample linkage review; known portal absence alone never proves a player stayed |
| Expanded pretraining corpus | Audited outcome years 2014–2024, restricted to each fold's training boundary, with up to three prior seasons (source history begins in 2011); recent pilot completed before expansion | Audited unique athletes/transitions, historical-ID continuity, FBS membership, era differences, and marginal usable examples per request; extend toward 2004 only if justified |
| Comparable labels | Same regular-season count/yard pairs as the transfer task, with athlete/school attribution checked in the outcome season | Observed values or zeros established by complete, reconciling boxes; unknown labels masked; no manufactured zeros for missing rows or exits |
| Destination context | Reuse the four audited prior-season team fields and their derived mix/volume features | Cutoff-valid provenance and missingness; no outcome-season roster inputs; add historical prior-team context only if coverage supports it |
| Fold manifests | Dataset version, athlete/school/year keys, source URLs, retrieval times, cutoffs, masks, exclusion reasons, and preprocessing/checkpoint lineage | No held-out outcome labels in pretraining, preprocessing, or tuning; overlap report for transfer and same-school cohorts |

A same-school example predicts season `s` from seasons at most `s-1`, with the school in `s-1` supplying destination context if used. Membership in season `s` is retrospective cohort/label evidence, not an August 1 predictor or proof of contemporaneous return intent. Restrict this corpus to verified continuers; graduation, departure, or missing outcome records are not zero-production stayers. Historical coverage before portal records begin requires affirmative same-ID school continuity and ambiguity checks, not a claim that all transfers were recorded.

Reuse the [API guide](cfbd_api_guide.md) and existing raw cache. Estimate uncached requests before each batch against the project's shared **3,000-call monthly budget**. Fetch season/category data once and join locally; avoid player-by-player or game-level history requests. Retrieve extra team boxes selectively for label verification; if reconciliation is unaffordable or incomplete, keep labels unknown. No new source or dependency is required for the data pilot. Optional recruiting, ratings, coaching, and roster attention must not delay the two core contributions.

**Feasibility gate:** Before training, publish per-fold usable pretraining counts, transfer history-depth counts, overlap, and estimated compute. Start with the recent pilot, then expand if learning curves and coverage justify it. If linkage or history is insufficient, stop and document the blocker, then revise retrieval scope or cohort explicitly; do not silently demote either required contribution or substitute an unverified dataset. Maintain a small network and fixed tuning budget before increasing architecture complexity.

### Same-school pretraining audit (October 11, 2026)

The 2014–2024 audit found **31,398 internally linked same-school transitions**, including **18,533 observed regular-season count/yard pairs from 9,255 unique athletes**. The other **12,865 transitions have unknown target pairs** and are excluded from the labeled size. These are transitions, not independent athletes. Position uses the prior-season roster; same-ID/name/school continuity and FBS membership are required in both adjacent seasons. Outcome-school/stat conflicts and known outcome-year portal conflicts are excluded. Same-ID stat/roster display names disagree on 673 labeled rows; these remain flagged for alias/identity review. Counts are provisional pending that review. Returned roster positions never change for shared IDs across adjacent years; the position breakdown is not certified historical position available at the cutoff.

| Prior-roster position | Continuers | Observed count/yard pairs | Unknown pairs | Unique labeled athletes |
| --- | --- | --- | --- | --- |
| QB | 4,215 | 2,552 | 1,663 | 1,303 |
| RB | 6,998 | 4,903 | 2,095 | 2,422 |
| WR | 13,758 | 7,916 | 5,842 | 3,944 |
| TE | 6,427 | 3,162 | 3,265 | 1,586 |
| **Total** | 31,398 | 18,533 | 12,865 | 9,255 |

| Outcome year | QB | RB | WR | TE | Observed pairs | Unknown pairs |
| --- | --- | --- | --- | --- | --- | --- |
| 2014 | 249 | 410 | 740 | 253 | 1,652 | 1,049 |
| 2015 | 256 | 420 | 772 | 260 | 1,708 | 1,225 |
| 2016 | 254 | 434 | 764 | 255 | 1,707 | 1,131 |
| 2017 | 253 | 461 | 785 | 266 | 1,765 | 1,076 |
| 2018 | 235 | 492 | 749 | 288 | 1,764 | 1,095 |
| 2019 | 240 | 475 | 748 | 280 | 1,743 | 1,008 |
| 2020 | 217 | 430 | 677 | 282 | 1,606 | 1,575 |
| 2021 | 231 | 491 | 733 | 340 | 1,795 | 1,453 |
| 2022 | 209 | 427 | 683 | 321 | 1,640 | 924 |
| 2023 | 216 | 460 | 626 | 315 | 1,617 | 1,103 |
| 2024 | 192 | 403 | 639 | 302 | 1,536 | 1,226 |
| **Total** | 2,552 | 4,903 | 7,916 | 3,162 | 18,533 | 12,865 |

| Held-out season | Permitted pretraining outcomes | Observed pairs | Unique labeled athletes | Overlapping held-out athletes | Earlier overlapping pretraining rows |
| --- | --- | --- | --- | --- | --- |
| 2023 | 2014–2022 | 15,380 | 7,800 | 273 / 362 | 541 |
| 2024 | 2014–2023 | 16,997 | 8,544 | 349 / 510 | 673 |
| 2025 | 2014–2024 | 18,533 | 9,255 | 418 / 638 | 687 |

Labeled history depth (any observed, roster-attributed passing/rushing/receiving stat season in the preceding three years): **0 seasons: 3,866; 1 season: 6,604; 2 seasons: 4,965; 3 seasons: 3,098**. This is observation coverage, not complete model-feature coverage. Each history stops at `s-1`; outcome rosters are used only for membership/labels. The 2021–2022 pilot contributed 3,435 observed pairs and passed internal coverage checks before expansion. Source histories cover 2011–2024; the pilot used 10 new snapshots and expansion used 35, for **45 data requests** against 2,452 remaining calls checked before retrieval.

**Interpretation and remaining work:** Missing statistics remain unknown; no missing-target box-score reconciliation was performed. The observed-label corpus may underrepresent zero-production continuers and cannot yet be described as a complete opportunity dataset. Historical ID/alias and position-timing review, transfer-specific history-depth auditing, feature construction, compute estimates, and training remain open. No 2025 outcome is used for pretraining. Held-out athlete overlap is expected in the primary chronological benchmark; an unseen-player sensitivity must purge those IDs from both pretraining and transfer training. Portal conflicts can only be checked from 2021 onward. FBS schools without returned roster records: none. New Mexico State has no returned passing/rushing/receiving stats for 2020.

Reproduce with `python scripts/audit_same_school.py` using the populated cache, or add `--fetch-missing` with `CFBD_API_KEY` exported after checking request budget. See [audit methods and exclusions](same_school_data_audit.md) and the local `outputs/same_school_audit.json` for row-level keys, target/history masks, overlap, source URLs, timestamps, and SHA-256 hashes. Raw snapshots and JSON outputs remain outside Git.

## Phases

### 1. Freeze the transfer cohort and audit the new data requirements

**Status:** Transfer extraction and label reconciliation completed on 2026-10-08; same-school coverage and 2014–2024 counts audited on 2026-10-11. Cohort/alias review, transfer-specific history-depth auditing, and training-feature construction remain pending.

**Why:** Establish a reliable shared dataset before committing compute to the two required contributions.

- **Inputs:** Existing portal/roster/stat snapshots, the proposed 2018–2024 transfer histories, and a 2021–2022 same-school outcome pilot with histories from 2018 onward.
- **Decisions:** Resolve the existing identity/position/cutoff issues; freeze targets, regular-season scope, retrospective timing, masks, and rolling folds. Verify historical ID continuity and same-school joins. Estimate uncached requests before retrieval. Audit multi-season depth and same-school label coverage; gate optional features on cutoff evidence.
- **Outputs:** Cohort/feature contracts, pilot coverage report, source/request manifest, and a reproducible pipeline producing both flat and sequence histories from one audited source table.
- **Success measure:** Clear per-fold counts and no ambiguous forced matches or unverified zeros. Record blockers before training if the required datasets cannot be constructed.

### 2. Establish conventional and neural forecasts with destination context

**Why:** Strong baselines establish whether destination information and extra history add predictive value.

- **Inputs:** Audited player histories, portal position, missingness flags, and the four prior destination team fields plus derived mix/volume.
- **Models and decisions:** Train persistence, a regularized tabular model, a gradient-boosted tree, and compact player-only/destination-aware MLPs. Compare one-season and matched three-season inputs. Use pooled position-specific heads initially; defer separate-position fits unless sample size supports them. Keep splits and evaluation rows identical and use both rolling validation folds.
- **Outputs:** Baseline checkpoints, predictions, learning curves, feature/context comparisons, and per-position/target MAE/RMSE.
- **Success measure:** Reproducible baselines and a paired estimate of destination context's value, including a null result.

### 3. Train the player-history sequence model from scratch

**Why:** Isolate the contribution of temporal modeling before adding pretraining.

- **Inputs:** Up to three pre-cutoff seasons, season-gap/observation masks, and the same destination vector as Phase 2.
- **Models and decisions:** Train a small GRU player encoder plus an MLP destination encoder and fusion heads. Use the same targets, scaled masked Huber losses, transfer rows, and small tuning budget as the matched-history MLP. Check variable sequence lengths, all-missing histories, and masked labels before full training. Run the destination-branch ablation and order diagnostic; do not start with game-level histories or a transformer.
- **Outputs:** Scratch sequence checkpoints, architecture settings, predictions, learning curves, and paired sequence-versus-flat-history results.
- **Success measure:** A trained sequence model and an interpretable estimate of what sequence structure adds at comparable capacity.

### 4. Pretrain on same-school transitions and fine-tune on transfers

**Why:** Test whether additional supervised football history improves learning from the small transfer cohort.

- **Inputs:** Audited 2014–2024 same-school transitions, restricted to each fold's training boundary and finalized after identity/label review; use the same sequence and flat-history schemas and target pairs as transfer training.
- **Models and decisions:** Pretrain both the GRU and matched-history MLP on player-only next-season outcomes. Use chronological internal validation for pretraining and fine-tuning separately. Transfer the player encoder, initialize destination/fusion/transfer heads afresh, and fine-tune end to end. Complete the required two-by-two comparison with Phase 2/3 scratch models using matched fine-tuning budgets and several fixed seeds. Build a separate pretraining checkpoint for each temporal fold; never reuse a later-fold checkpoint in an earlier fold. During internal fine-tuning validation, also restrict pretraining outcomes and fitted transformations to years before that internal validation season; only after choosing durations may the outer-fold refit use all permitted training years.
- **Outputs:** Fold-specific pretraining manifests/checkpoints, fine-tuned models, corpus/overlap counts, compute logs, learning curves, and paired pretraining gains by architecture and target.
- **Success measure:** Both required contributions have controlled empirical tests. Report negative transfer if pretraining worsens transfer forecasts; increasing the corpus or model size is not an automatic remedy.

### 5. Complete ablations and freeze model selection

**Why:** Separate added data, sequence structure, and destination information before the final test.

- **Inputs:** All four matched-history models, the one-season baselines, and 2023/2024 forward-validation predictions.
- **Analyses and decisions:** Select settings with the position-balanced normalized yards MAE averaged equally over 2023/2024 and fixed seeds. Complete paired differences, history-depth slices, pretraining overlap review, and capacity/compute comparisons. Run athlete-purged and matched complete-input sensitivities as feasible; refit all affected preprocessing and pretraining. Prioritize the required matrix over additional architectures or features.
- **Outputs:** Development benchmark/ablation tables and frozen eligibility, features, architecture, seeds, preprocessing rules, and training durations.
- **Success measure:** A reviewable experiment contract with no decisions based on 2025 model performance.

### 6. Validate, interpret, and report

**Why:** A useful result must hold beyond one aggregate score and communicate its limits.

- **Inputs:** Frozen test predictions, model versions, cohort metadata, and feature provenance.
- **Analyses and decisions:** Freeze choices from 2023/2024 forward validation, refit transfer models on 2021–2024 with same-school pretraining outcomes through 2024 only, and evaluate the frozen comparison suite once on 2025. Report the primary normalized yards score, position/target MAE and RMSE, paired model differences, grouped uncertainty, seed variation, unseen-player and complete-input sensitivities, zero-production cases, and out-of-support programs. Keep optional leave-one-year-out analysis within development years. Distinguish information gains from architecture gains and predictive association from causal effects.
- **Outputs:** Final results and uncertainty tables, case studies, limitations, reproducibility instructions, and a course report.
- **Success measure:** Destination context, sequence modeling, and same-school pretraining each have answers supported by matched comparisons and honest uncertainty, whether results are positive or negative.

### Future work: destination-roster attention

Only after Phases 1–6, if time permits, audit dated destination roster snapshots and train a set/attention encoder over competitors at the player's position. Exclude the focal transfer, attach only pre-cutoff player histories, and compare against the fixed-vector destination branch on matched eligible rows. Stop this extension if historical membership cannot be established. Outcome-season rosters used for identity and label checks do not meet this requirement.

### Optional: destination scoring and demo

After the course project, a scoring tool could project a player across eligible destination snapshots and show predicted playing time, ball opportunity, production, uncertainty, and support wherever those labels were validated. A later demo could also compare portal players for one team. These are **destination-conditioned projections**, not claims about recruiting feasibility, marginal team value, or the causal effect of choosing a school.

## Next milestone

Close the transfer cohort and historical alias/identity review, audit transfer-specific three-season history coverage, and freeze feature/label masks and compute budgets. Same-school outcome years 2014–2024 now provide 18,533 observed target pairs before final review, with fold sizes and overlap documented above. Then establish baselines, train the scratch GRU, and pretrain/fine-tune both encoders for the required comparison matrix. Phases 2–6 remain planned; no trained-model gains have been established. Playing-time/injury models, game-level sequences, transformers, and destination-roster attention remain future work.

## Non-negotiable research safeguards

- Preserve original source data and record retrieval time, season, cutoff, definitions, and transformations.
- Do not treat missing statistics as verified zero participation or train on information unavailable at the cutoff.
- Keep the focal player out of destination roster context; prevent future outcomes from entering preprocessing or pretraining.
- Report matched model comparisons, position and season counts, and uncertainty; do not present hypothetical numbers as results.
- Recheck CFBD definitions, access terms, and related literature before making API, novelty, or publication claims.

CS230's [project criteria](https://cs230.stanford.edu/project/) evaluate technical quality, significance, and novelty and require substantive deep learning training. The final report should make the trained models, architecture choices, experimental comparisons, and lessons from negative as well as positive results clear.
