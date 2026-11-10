# Phase 1 dataset contract

Frozen October 20, 2026 as **retrospective-v1**. This supersedes the provisional eligibility counts in the Phase 0 and same-school audits. It freezes data eligibility, raw feature definitions, label masks, temporal folds, and compute ceilings. This build fits no learned preprocessing. Subsequent baseline training and throughput measurements are documented in [Phase 2](phase2_baselines.md).

## Reproduce

From the repository root with the existing cache:

```sh
.venv/bin/python scripts/build_phase1_dataset.py
.venv/bin/python -m unittest discover -s tests -v
```

The builder is offline, requires no API key or new dependency, and fails if a required snapshot is absent, malformed, or inconsistent. It never downloads missing files or substitutes empty data. Read the [CFBD API guide](cfbd_api_guide.md) before retrieving prerequisites for a new clone. The initial build used 520 existing snapshots and **zero API calls**; the shared monthly budget remains 3,000 calls.

The machine-readable configuration is [`config/phase1.json`](../config/phase1.json). Outputs under ignored `data/processed/phase1/` are:

| File | Contents |
| --- | --- |
| `source.jsonl` | Shared source table: eligible example keys, three history slots, targets, masks, and source paths |
| `flat.jsonl` | Flat-history view in oldest-to-newest order |
| `sequence.jsonl` | Three-timestep view with exactly the same information and example order |
| `review.jsonl` | Accepted and excluded candidate decisions, evidence, reasons, and available target masks |
| `manifest.json` | Source URLs, retrieval times, SHA-256 hashes, script/config/output hashes, schema, coverage, folds, overlap, evaluation scales, and compute estimates |

These files are generated data; do not commit them. The manifest's source and output hashes identify the exact inputs and dataset. Build timestamps and elapsed time may change on repetition; example/view/review contents are deterministic for the same snapshots and configuration. The review file contains outcome evidence and must never serve as model input.

## Identity, position, and label decisions

Transfers require a unique exact normalized full-name match at each named school, the same athlete ID at both schools, and exactly one distinct roster record for that ID in each adjacent season. Both schools must be FBS in their respective seasons. Portal position must agree with both returned roster positions. The portal entry timestamp must precede August 1 at 00:00 UTC of the outcome year.

Same-school examples reuse the existing audit's affirmative same-ID/name/school continuity, FBS membership, and known portal-conflict checks. Returned adjacent-season positions must agree. Missing outcome rosters, departures, and conflicting school records are excluded, never assigned zero labels.

Both cohorts exclude outcome stat/roster name disagreements and outcome statistics credited to another school. Alias flags include plausible nickname/suffix variants, but internal same-ID evidence does not independently verify an alias. **All unresolved aliases are excluded from v1**, rather than automatically accepted or fuzzy matched. Exclusion reasons overlap; their counts must not be added together. Duplicate eligible athlete/outcome-year events fail the build for adjudication.

Historical position timing remains unverified: the cached rosters return unchanged positions across adjacent seasons, and the retrieval date does not prove historical availability. In v1 these fields define retrospective cohort/head membership; we omit roster year/class, measurements, recruiting, coaching, ratings, and outcome-roster features. This is not independent certification of historical IDs or positions. Restoring flagged aliases or claiming a strict historical-position benchmark requires separate dated evidence and a new dataset version.

Targets are regular-season pairs, with separate position heads:

| Position | Count | Yards |
| --- | --- | --- |
| QB | Passing attempts (`ATT`) | Passing yards |
| RB | Carries (`CAR`) | Rushing yards |
| WR, TE | Receptions (`REC`) | Receiving yards |

An observed season pair is used directly. For transfers with an absent field, the builder reruns the existing category reconciliation against cached completed schedules and player/team boxes. It requires at least one completed game, unique game IDs, complete boxes, and reconciling totals before accepting a replacement pair or a verified zero. Observed game values also receive a name check. An unsuccessful check leaves the target unknown. The same-school corpus receives no new box-score zero reconciliation.

Only complete, verified pairs enter the supervised dataset, so both target masks are true there. Unknown or partial pairs remain in the review records with their available values and masks; they are excluded from supervised training. Zero production never establishes participation, DNP, or injury status.

Destination knowledge by August 1 is also unverified. **This remains a retrospective preseason benchmark**, using the documented working convention that portal year maps to outcome year. Prospective destination-conditioned claims require dated destination evidence. Outcome-season roster membership and game boxes establish cohorts/labels only.

## Feature contract

Each example has exactly three calendar slots at offsets `[-3, -2, -1]`. Each slot contains the head-specific count/yard fields, individual observation masks, roster-presence and identity-verification flags, and its relative year. The history follows the athlete across earlier schools. A missing or ambiguous roster ID, roster-name conflict, or unverified stat alias masks that slot's values. A valid roster with absent stats also has unknown values, not assumed zero production.

Padding flags are explicitly false for all calendar slots: the available data cannot distinguish a pre-career season from a missing roster observation. Keep those missing calendar slots and their offsets when constructing GRU inputs. Do not compact observed seasons together or treat a missing slot as a verified pre-career timestep. Completely missing histories remain eligible and must receive the planned missing-history representation.

The transfer destination vector contains prior-season `netPassingYards`, `passAttempts`, `rushingYards`, and `rushingAttempts`, followed by `playVolume = passAttempts + rushingAttempts` and `passFraction = passAttempts / playVolume`. Derived fields require their inputs; a zero play volume has an unknown fraction. Each destination value has its own observation mask. Same-school pretraining is player-only: its destination values are null and masked, not fabricated historical context.

The flat and sequence views contain identical history values, masks, offsets, roster flags, position, destination vector/masks, targets, and example keys. The flat values and observation masks flatten the three-by-two arrays in row order. Names, school identifiers, source paths, outcome evidence, and athlete IDs are bookkeeping, not numeric predictors. Position uses the fixed order QB/RB/WR/TE when encoded. Do not infer extra features from bookkeeping fields.

No scaling or imputation is fitted during this build. Preserve nulls and masks until fold-specific preprocessing. Any feature imputation/scaling, target scaling, and checkpoints must be fitted inside the appropriate training partition and recorded; do not silently discard held-out rows for missing features. Use the outline's shared pretraining-training transformations for matched scratch/pretrained neural comparisons, and transfer-training-only scales for evaluation.

## Frozen coverage

The stricter checks retain **1,799 transfer events from 1,547 athletes**, compared with the earlier 1,983 provisionally labeled pre-cutoff events. These include 1,516 observed season pairs and 283 verified zero pairs. The 368 unresolved portal identities remain excluded. Other review flags include 77 portal/roster position disagreements, 83 outcome stat-name disagreements, 30 globally ambiguous adjacent-roster IDs, and one conflicting outcome stat school; these overlap and include candidates excluded on other grounds.

| Transfer outcome year | QB | RB | WR | TE | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2021 | 27 | 37 | 71 | 12 | 147 |
| 2022 | 67 | 52 | 114 | 26 | 259 |
| 2023 | 75 | 64 | 145 | 58 | 342 |
| 2024 | 108 | 88 | 186 | 77 | 459 |
| 2025 | 112 | 110 | 258 | 112 | 592 |
| Total | 389 | 351 | 774 | 285 | 1,799 |

There are **17,860 same-school labeled transitions from 8,922 athletes**, down from 18,533 provisional pairs after excluding 673 labeled outcome aliases. Another 15 alias flags occur among already unknown-target transitions. The original 12,865 unknown pairs remain outside the supervised corpus. Its observed-label selection may underrepresent zero-production continuers.

| Complete head-specific history pairs | Transfers | Same-school |
| --- | ---: | ---: |
| 0 | 277 | 3,954 |
| 1 | 335 | 6,350 |
| 2 | 573 | 4,684 |
| 3 | 614 | 2,872 |

The manifest also reports depth using any observed passing/rushing/receiving field, per-year/position coverage, and history exclusion reasons. This differs from complete head-specific pair coverage; neither establishes participation. History depth is not an eligibility filter.

## Folds and leakage controls

| Held-out year | Transfer training years / rows | Held-out rows | Permitted same-school outcomes / rows |
| --- | --- | ---: | --- |
| 2023 validation | 2021–2022 / 406 | 342 | 2014–2022 / 14,969 |
| 2024 validation | 2021–2023 / 748 | 459 | 2014–2023 / 16,461 |
| 2025 test | 2021–2024 / 1,207 | 592 | 2014–2024 / 17,860 |

The manifest lists exact example IDs for each partition. Internal transfer validation uses the last training season. Its pretraining corpus ends before that internal validation season. Each internal/outer pretraining corpus also has a chronological duration-selection partition: its last permitted outcome year is validation and earlier years are training. Refit on the full permitted corpus only after choosing duration. Never reuse a checkpoint across a later-to-earlier boundary.

Freeze all model choices and durations using development years before the final refit. Final-fold internal partitions are bookkeeping, not permission to tune on 2025 performance. 2025 labels have been audited for data integrity; no model has been evaluated on them.

The primary score remains the outline's position-balanced normalized yards MAE. The manifest stores positive finite population-standard-deviation scales from each outer transfer-training cohort and each internal transfer-training cohort. Evaluation rows are identical across models. Missing position labels or zero/nonfinite scales fail the build.

Held-out athlete overlap is expected in this chronological benchmark:

| Held-out year | Overlap with transfer training: athletes / rows | Overlap with pretraining: athletes / rows |
| --- | ---: | ---: |
| 2023 | 40 / 41 | 261 / 519 |
| 2024 | 68 / 70 | 321 / 619 |
| 2025 | 138 / 146 | 381 / 623 |

Athlete-purged partition IDs remove held-out athletes from **both** corpora and all their inner partitions. They are a sensitivity, not a substitute for the main split. Refit transformations, evaluation scales, and checkpoints after purging; the main-fold scales are not purged-fold scales. No year-agnostic split or 2025 model-selection experiment is introduced.

## Compute gate and next step

The configuration caps each network at 100,000 parameters, three configurations per architecture, batch size 64, 100 pretraining epochs, and 200 transfer epochs, with fixed seeds 0/1/2. These are upper limits, not a requirement to exhaust a sweep. Reserve 0.5 device-hours for throughput pilots, 12 for development, and three for the frozen final refit/evaluation. Baselines, ablations, and sensitivities share those caps.

The required two-by-two comparison has an upper bound of 288 development fits when counting both duration selection and refitting, the separate inner/outer pretraining boundaries, all configurations, and all seeds. The frozen final comparison needs 18 fits. The manifest computes optimizer-step ceilings from actual partition sizes; wall-clock estimates were unmeasured at dataset freeze. The inspected local machine is arm64 with 11 logical CPUs. The subsequent [Phase 2 pilot](phase2_baselines.md) measured CPU MLP/GRU throughput and estimated the required development matrix at 1.223 hours with a two-times margin. Record consumption against the shared limits and rerun the pilot after training implementation changes.

Phase 2 completed persistence, regularized tabular, boosted-tree, and MLP development baselines on this documented retrospective dataset. External historical-position/identity certification, restoring excluded aliases, and improving unknown same-school labels remain separate data-quality work. They block stronger data claims, not the explicitly limited retrospective baseline experiment.
