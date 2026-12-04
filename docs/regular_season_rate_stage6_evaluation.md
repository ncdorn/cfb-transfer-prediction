# Stage 6: 2025 outcome audit and one-time evaluation

Started December 2, 2026 after the user authorized collection/audit of 2025 outcomes and evaluation of all five models using the existing sealed predictions. Models, settings, checkpoint files and predictions must remain unchanged. The [R5 v2 contract](regular_season_rate_final_evaluation_v2.md) and [Stage 5 prediction seal](regular_season_rate_stage5_predictions.md) govern this stage.

**Evaluation complete; results finalized December 3, 2026.** The independent audit passed all seven frozen gates without waivers. All five variants were evaluated once, using the existing sealed predictions, on the same **432 complete positive-GP rate pairs**. Models, checkpoints, settings and predictions are unchanged. Remaining course-report polishing and submission are separate follow-up work.

## Source and collection contract

[`config/outcomes_2025_audit.json`](../config/outcomes_2025_audit.json) pins the final contract, sealed run/predictions, original numerator source, roster/schedule/stat snapshots and existing participation helpers. [`scripts/audit_2025_outcomes.py`](../scripts/audit_2025_outcomes.py) collects/builds evidence in isolated directories. [`scripts/publish_2025_outcomes.py`](../scripts/publish_2025_outcomes.py) independently checks evidence and publishes the final runner's outcome-only interface. Neither helper fits a model or computes model errors.

The main archived phase1 source file was a cloud placeholder. A readable worktree copy matches its exact frozen SHA256 (`08980bb83730e05f078a4324ff677986e8ccdc6f721f37b23fc44404fb115ceb`). Retain its original 592 count/yard numerator pairs and identities. The independent current CFBD snapshot audit finds 481 exact observed-total matches and 111 original box-score-verified zeros absent from current season-stat tables; no numerator revisions are introduced and absence alone is never converted to zero. The cached roster is copied read-only into the isolated prerequisite directory. Six CFBD API requests supply 2025 regular/postseason schedules, FBS team aliases and three regular-season stat-category snapshots; the latter provide actual observed production for additional validation players.

Regular-season GP follows the existing official Sidearm/WMT rules and CFBD game classifications, including conference championships and excluding bowls/playoffs. The same 1.5-second/domain spacing, robots handling, TLS verification and per-source parsers apply. Registered sources only; StatCrew remains disabled. Unknown identities, missing participation, unregistered sources, source-horizon conflicts and unsupported official data stay unknown. There is no coverage quota and no new waiver.

Data/evidence directories:

- `data/raw/cfbd_outcomes_2025_v1/`: isolated prerequisite snapshots.
- `data/raw/regular_season_participation/official_outcomes_2025_v1/`: official responses and hashed metadata/bodies.
- `data/processed/regular_season_participation/outcomes-2025-v1/`: inventory, frozen sample rounds, source/identity/GP evidence, outcome-only bundle and audit handoff.
- `outputs/regular_season_rates/finalization/stage6_2026_12_02/`: authorization and final execution/review evidence.

## Validation and processing record

Inventory all 592 exact candidate IDs across 130 schools. For independent GP validation, also inventory other QB/RB/WR/TE roster players at those same 2025 schools: 4,535 candidate/validation records altogether. Available CFBD production stays observed and missing production stays masked; extra validation players never enter model prediction or scoring cohorts.

Freeze school ordering by the original `sha256(school|season|seed)` before official collection. Once horizons are audited, select the first five eligible school/seasons per postseason-team stratum, then append only deterministic hash-order support top-ups. Preserve each round's eligible order, horizon and label basis, original sample and failed-support triggers, so the publisher can independently reconstruct ordering and stopping. Never remove or reselect a school. The initial 11-school sample includes one support top-up, South Florida; its expected season-tier support is 318 records. Required actual support remains 300 total, 20 GP1–3, 20 without a complete model-production pair, 50 GP≥12 and 100 postseason-team records, with ≥98% exact agreement between independent game-level aggregation and season-minus-postseason GP.

The frozen historical composite-name rule accepts only exact, unique full-name components corroborated by the full school roster. Early offline builds exposed formats rejected by that rule (extra-comma suffixes and different-surname components). Preserve those failed build logs and script snapshots in `processing_history.json`/`processing_attempts/`. The collection adapter now records explicit rule rejections as unknown GP, retains rejected identity evidence, and excludes untrusted identities from validation. It introduces no alternate matching method. All accepted aliases still use the original helper unchanged. All accepted GP=0 records undergo the existing independent all-category production/participation audit.

The publisher recomputes validation and every accepted-label identity/horizon/numerator/GP invariant; checks every known tier discrepancy across the full inventory; verifies all zero-GP audits; and constructs exactly 592 outcome-only records with unknowns included. Raw official metadata and body hashes are rechecked and included directly in accepted evidence. All seven gates must pass without waivers, with a separate independent review bound to the exact audit-summary hash. Historical report booleans for the old labels-v3 rules/StatCrew gates are not reused as 2025 acceptance evidence.

## Evaluation handoff

After audit acceptance, run only the unchanged frozen runner's `evaluate` action on the Stage 5 directory, using the accepted outcome-audit manifest. Its exclusive evaluation marker prevents silent repeat scoring. It reads the saved five-model predictions, never refits or regenerates forecasts. Preserve the original run, checkpoints, prediction file and seal hashes, and keep audit/scoring ledgers.

The accepted audit was published before the single evaluation. The immutable prediction run still records that no outcomes were evaluated when predictions were saved; `evaluation_ledger.json` separately records the successful authorized test evaluation. The completed run must not be evaluated again or used to change the models or predictions.

## Final audit and coverage

The initial 11-school game-level comparison had 286 records and 280 exact matches (97.9021%): below both the 300-record support requirement and 98% agreement. Because support was inadequate, the frozen append-only rule added the next eligible school, Indiana. All original records and six discrepancies remained in the denominator. The final 12-school validation has **304/310 exact matches (98.0645%)**, with 80 GP1–3 records, 74 without a complete production pair, 102 GP≥12 and 203 postseason-team records. Every support minimum and the unchanged agreement threshold pass. No school was removed and no further top-up was permitted after support passed.

Across the full 4,535-record audit inventory, all 16 known season/game GP discrepancies remain unknown, including one candidate. All 31 accepted GP=0 claims were independently checked against participation/production evidence; only one belongs to the 592-model-candidate cohort. Independent review verified 2,606 evidence-file hashes, frozen protocol/selection bindings, exact outcome extraction, numerator preservation and the zero-GP audits before approval. Registered-source collection used 1,310 official network requests plus the six CFBD requests, with no HTTP-error retry passes. Fifty focused audit/parser/identity tests passed.

| Position | Candidates predicted | Verified GP | Rate pairs | Verified GP=0 |
| --- | ---: | ---: | ---: | ---: |
| QB | 112 | 83 | 83 | 0 |
| RB | 110 | 76 | 76 | 0 |
| WR | 258 | 191 | 191 | 0 |
| TE | 112 | 83 | 82 | 1 |
| Total | 592 | 433 | 432 | 1 |

Thus 432/592 (73.0%) support rate scoring; 159 unknown GP rows and one verified GP=0 row cannot supply defined rates. All 592 retain their original predictions. The scoring cohort contains 432 athletes and 106 destination schools. Of the 433 GP labels, 257 are game-level, 101 season-minus-verified-postseason and 75 season-with-no-postseason. No unknown GP was turned into zero.

| Unknown-GP reason | Candidates |
| --- | ---: |
| `scope_unresolved` | 59 |
| `no_official_name_match` | 53 |
| `platform_requires_game_level` | 10 |
| `unsupported_composite_identity_unknown` | 1 |
| `official_possible_split_rows_need_game_level` | 7 |
| `season_report_unavailable` | 16 |
| `identity_or_numerator_contradicted` | 5 |
| `no_registered_official_source` | 7 |
| `validation_disagreement` | 1 |

The independent schedule audit checked 1,451 games from initially accepted horizons; 41 opponent-display flags reduce to 17 ordinary abbreviation/name pairs, with no opponent contradiction found. Subsequent complete-box checks can still withhold a school/season for participation/report defects. These unresolved sources, identities and records remain excluded by the original rules, not by forecast errors. Coverage is selective; results apply to players with independently verified positive regular-season GP, not unconditional availability or the entire592-candidate population.

## Frozen test results

S is the equal-position/equal-target normalized rate MAE using transfer-training position scales (ddof0); lower is better. GRU scores are means of three seed errors, never errors of an averaged forecast. GP MAE is a secondary, row-weighted diagnostic on all 433 verified GP labels, including zero.

| Role/model | S | GRU seed-score SD | Auxiliary GP MAE |
| --- | ---: | ---: | ---: |
| Primary: player-only pretrained GRU | 0.7000 | 0.0048 | 2.6189 |
| Secondary: player-only boosted tree | 0.7104 | — (single fit/rule) | 3.0320 |
| Comparison: destination-context pretrained GRU | 0.6968 | 0.0179 | 2.6651 |
| Comparison: destination-context boosted tree | 0.7057 | — (single fit/rule) | 3.0346 |
| Baseline: persistence | 0.8470 | — (single fit/rule) | 3.2425 |

The destination GRU has the lowest point estimate, while the primary GRU's point estimate is lower than the secondary tree's. **All declared paired 95% intervals include zero**, so these comparisons do not establish a clear difference. Primary/secondary roles remain fixed. Destination versions use their own previously selected settings and durations; their contrasts compare full pipelines and do not isolate the causal effect of destination context. Additional comparisons are descriptive, without multiplicity adjustment.

| Frozen paired contrast | S difference | Athlete-cluster 95% interval | Destination-cluster 95% interval |
| --- | ---: | --- | --- |
| Primary GRU minus secondary tree | -0.0104 | [-0.0355, 0.0099] | [-0.0334, 0.0123] |
| Destination GRU minus player GRU | -0.0032 | [-0.0184, 0.0116] | [-0.0159, 0.0100] |
| Destination tree minus player tree | -0.0046 | [-0.0221, 0.0128] | [-0.0220, 0.0144] |

All 1,000 draws supported every position for each grouping. These are the frozen paired percentile intervals with fixed training scales and seed-mean absolute errors; they condition on the selected configurations and omit development-selection/repeated-tuning uncertainty.

| GRU seed | Player-only S | Destination-context S |
| --- | ---: | ---: |
| 0 | 0.7021 | 0.6836 |
| 1 | 0.7045 | 0.6845 |
| 2 | 0.6934 | 0.7221 |

## Frozen sensitivities

Same saved predictions, no retraining. The numerator-disagreement sensitivity drops flagged rows from scoring and training evaluation-scale estimation only. Other slices retain all-accepted training scales. Slice scores are conditional on their respective populations; they are not new selection criteria. The unknown-source slice has zero rate pairs and correctly reports null.

| Slice | Rate pairs | Player GRU | Player tree | Destination GRU | Destination tree | Persistence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exclude flagged numerator discrepancies | 408 | 0.6731 | 0.6866 | 0.6682 | 0.6776 | 0.8237 |
| At least one verified history GP | 378 | 0.7174 | 0.7301 | 0.7150 | 0.7250 | 0.8635 |
| All three history GP slots | 113 | 0.6618 | 0.6838 | 0.6654 | 0.6672 | 0.7623 |
| Game-level source | 256 | 0.7418 | 0.7495 | 0.7395 | 0.7512 | 0.8939 |
| Season minus verified postseason | 101 | 0.6942 | 0.7176 | 0.6843 | 0.6811 | 0.7903 |
| Season with no postseason | 75 | 0.5919 | 0.5933 | 0.5895 | 0.5991 | 0.7666 |

## Raw regular-season rate errors

Entries are means of seed-specific MAE/RMSE values. Count means pass attempts for QBs, carries for RBs and receptions for WRs/TEs. These are per-game units. GP is auxiliary and rate×12 is display-only 12-game pace; no full-season total endpoint was scored.

| Model | Position | Count/G MAE | Yards/G MAE | Count/G RMSE | Yards/G RMSE |
| --- | --- | ---: | ---: | ---: | ---: |
| Primary: player-only pretrained GRU | QB | 9.315 | 69.428 | 11.196 | 80.929 |
| Primary: player-only pretrained GRU | RB | 4.240 | 21.665 | 5.587 | 29.699 |
| Primary: player-only pretrained GRU | WR | 1.168 | 15.968 | 1.538 | 20.827 |
| Primary: player-only pretrained GRU | TE | 0.655 | 7.749 | 0.929 | 10.927 |
| Secondary: player-only boosted tree | QB | 8.954 | 68.415 | 10.379 | 78.408 |
| Secondary: player-only boosted tree | RB | 4.153 | 22.205 | 5.445 | 29.447 |
| Secondary: player-only boosted tree | WR | 1.206 | 17.116 | 1.576 | 21.935 |
| Secondary: player-only boosted tree | TE | 0.698 | 7.864 | 0.981 | 11.193 |
| Comparison: destination-context pretrained GRU | QB | 9.079 | 68.026 | 10.831 | 79.642 |
| Comparison: destination-context pretrained GRU | RB | 4.267 | 22.388 | 5.714 | 30.407 |
| Comparison: destination-context pretrained GRU | WR | 1.169 | 15.911 | 1.542 | 20.877 |
| Comparison: destination-context pretrained GRU | TE | 0.635 | 7.701 | 0.926 | 10.954 |
| Comparison: destination-context boosted tree | QB | 9.234 | 67.956 | 10.741 | 77.237 |
| Comparison: destination-context boosted tree | RB | 4.174 | 21.897 | 5.629 | 29.780 |
| Comparison: destination-context boosted tree | WR | 1.181 | 16.656 | 1.536 | 21.137 |
| Comparison: destination-context boosted tree | TE | 0.680 | 7.916 | 0.965 | 11.135 |
| Baseline: persistence | QB | 10.988 | 75.189 | 13.753 | 94.878 |
| Baseline: persistence | RB | 5.212 | 28.860 | 6.687 | 37.652 |
| Baseline: persistence | WR | 1.453 | 20.100 | 1.834 | 25.768 |
| Baseline: persistence | TE | 0.780 | 8.771 | 1.075 | 11.961 |

## Execution, hashes and final checks

The accepted outcome-only bundle and independent review live in `data/processed/regular_season_participation/outcomes-2025-v1/`. The unchanged final runner wrote `evaluation_started.json`, `test_report.json` and `evaluation_ledger.json` beside the original sealed Stage 5 prediction artifacts. New ledgers/reports do not alter the original run, checkpoints or predictions.

The single executed scoring command was:

```sh
LOKY_MAX_CPU_COUNT=1 /private/tmp/cfb-stage3-venv/bin/python scripts/run_rates_final_v2.py evaluate \
  --release-test-seal \
  --output-dir outputs/regular_season_rates/finalization/stage5_2026_12_02/refit \
  --outcome-audit data/processed/regular_season_participation/outcomes-2025-v1/accepted_outcome_audit.json
```

This command is recorded for reproduction provenance; do not execute it again. Postprocessing below reads the saved report, not model predictions or recomputed forecast errors.

| Artifact | SHA256 |
| --- | --- |
| Frozen v2 config | `2c0552988de217708ccb731d02d6d6771ade707c15921b29ad78e4dc0eb69a46` |
| Accepted outcome audit | `7278b5184a046e6794106d2b831baa5165ff61c6b00f5b325121eed54cb4ff0b` |
| Outcome-only bundle | `8cd65184ed01c99d0f7c6769559841473fbf2d38074aa31170f763afa10c6bfe` |
| Original sealed predictions | `d253a87c249bb9479c9f85479774789e4c64709164c0adfa01372109ceba56cf` |
| Original sealed run | `76260a607f69711147299cd3b5d2f6da05bb9dadf86873763de7ff2329305795` |
| Final test report | `dbd801904e0eea0198201fe38adcc6e1f22131a3a2245cb141eebc08e10a124c` |

The evaluation ledger records success and **0.006699 cumulative final device-hours** (24.12s, including Stage 5 refit), within the shared 3h budget. Outcome collection and source-audit bookkeeping are recorded separately; development compute remains 1.383818h. All 14 checkpoint hashes, the config, original run, prediction file and prediction seal match their pre-evaluation values.

Local result handoff: `outputs/regular_season_rates/finalization/stage6_2026_12_02/{results.json,pre_evaluation_integrity.json,post_evaluation_integrity.json,audit_tests.log}`. `results.json` summarizes the saved report only. The accepted audit binds source evidence and the independent review; the final report binds that audit and the unchanged prediction seal. No model, seed, duration, label acceptance rule or forecast was revised using test errors.

Final manuscript formatting, figures/case studies and actual course submission remain follow-up work. Preserve the original totals/full-season explorations, negative development experiments, per-family search accounting and conditional-coverage/tuning limitations when incorporating these results into the report.
