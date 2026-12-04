# Regular-season rates: finalization plan

Saved December 2, 2026 from the agreed staged plan. This is the next-step plan for [R5](regular_season_rate_plan.md#r5-freeze-the-revised-final-test-contract). The final model/test contract is now recorded in the [Stage 4/R5 contract](regular_season_rate_final_evaluation_v2.md). The original totals experiments and rates-v1 artifacts remain historical references.

**Stages 1–5 are complete; Stage 6 outcome auditing and one-time evaluation are complete, with results finalized December 3, 2026.** [Final results and audit evidence](regular_season_rate_stage6_evaluation.md): all seven gates pass, 304/310 validation comparisons agree, and the frozen five-model lineup was scored on 432 positive-GP rate pairs. All 592 candidates retain their original 5,328 forecasts. Models and predictions are unchanged. Final manuscript/figures/case studies and actual submission remain separate follow-up work; no model or label changes against test errors.

## Stage 1. Reconcile the experiment record

- Establish rates-v2/labels-v3 as the working development baseline, retaining the exact versions, hashes and label-gate waivers.
- Confirm the current primary candidate (`gru_pretrained_h3_player`, tuned c8) and secondary (`boosted_tree_h3_player`, R3 c2), including settings, development scores and checkpoint lineage.
- Inventory completed experiments, candidate counts per variant/family, saved verification evidence and cumulative compute. Keep chronological selection evidence separate from shuffled-split diagnostics.
- Record stale documentation, reproducibility limitations and work that must finish before R5. Update navigation without changing historical experiments or executable contracts.

**Gate:** one authoritative, evidence-linked [Stage 1 record](regular_season_rate_stage1_audit.md). This establishes the baseline; final model choices and training durations remain unfrozen.

## Stage 2. Finish collection and audit

Execution and coverage are recorded in the [reserved-player history audit](reserved_player_history_audit.md).

**Completed input-history deliverable:** `reserved-history-v3` retains all 592 reserved examples and masked outcomes, adds 157 accepted history GP slots, preserves all 813 previous GP values, and passes the unchanged validation requirements (915/916 exact agreement). All three input views reproduce. Unknown/unsupported histories remain masked. Development data and pretraining are unchanged; the separate outcome-label gate is still pending.

- Complete the three pre-cutoff history slots for the 592 reserved transfers using the existing source, identity and regular-season horizon rules. The prediction cutoff is August 1 00:00 UTC of the outcome year; their history seasons end by 2024.
- Report coverage by history depth, position, year and source tier. Preserve missingness and all eligible prediction rows; unknown participation is not GP=0.
- If expanding same-school pretraining, version and audit the additional corpus before comparing models. Preserve chronological boundaries and exclude outcomes after 2024 from the eventual final refit.
- Preserve existing artifacts. If collection changes development features or labels, version the dataset and rerun affected comparisons before selection. Existing labels-v3 waivers apply only to their pinned accepted-label hash.
- The separate 2025 outcome-participation collection and audit is required before final scoring, but is deferred while the test stays sealed. Freeze its acceptance/sample rules before examining model errors; do not relax them to obtain coverage.

**Gate:** versioned, audited input histories and any expanded development corpus, with coverage and exclusions recorded. The outcome-label gate remains pending until the seal is explicitly released and that audit passes.

## Stage 3. Run one bounded final development experiment

Execution follows the [frozen augmentation contract and results record](regular_season_rate_augmentation.md). The user chose augmented views of the existing audited same-school corpus for expanded pretraining; no new independent player labels are added.

**Completed:** all four arms ran, the six reference fits reproduced c8 exactly, and all 24 transfer/12 new pretraining checkpoints verified. No augmentation qualifies; retain the unaugmented c8 primary and the boosted-tree secondary. S: reference 0.6978, truncation 0.7000, noise 0.6988, expanded augmented pretraining 0.7016. Cumulative development compute is 1.373219 hours. Tuning stops here; final durations and the test contract belong to Stage 4.

The executed scope was four arms at fixed settings, using the existing tuned player-only GRU as the reference:

| Arm | Change |
| --- | --- |
| Reference | Unchanged tuned GRU |
| History truncation | Randomly remove older history during training |
| Input noise | Small perturbations of observed training statistics |
| Expanded pretraining | Additional augmented views of the existing audited same-school examples |

One setting per intervention, probabilities/strengths, pretraining/fine-tuning scope, seeds, compute estimate, tie-breaking and the adoption rule were frozen in the executable Stage 3 contract before the first real-data fit. The table summarizes that executed scope; use the linked contract for exact settings. Truncation preserves calendar offsets and masks. Noise preserves masks and the relationships among totals, GP and derived rates without perturbing validation inputs or labels. The changed pretraining recipe was refit at every required chronological boundary.

Use the 2023/2024 forward-validation folds, seeds 0/1/2 and existing rate score. Keep an augmentation only if it improves both years; report paired athlete/destination uncertainty, every attempted candidate and negative results. Keep the reference if no arm qualifies. Do not choose new combinations or another hyperparameter grid after inspecting these results.

**Gate:** final development decision and complete search accounting; stop tuning after this stage.

## Stage 4. Freeze R5 and verify the evaluation path

**Completed:** the [executable R5 contract and final runner](regular_season_rate_final_evaluation_v2.md) freeze the unaugmented c8 primary, c2 tree secondary, persistence baseline and the user-requested destination-context GRU/tree comparisons (v2 amendment). Player-only pretraining epochs 30/24/44, fine-tuning 66/84/88, tree 42; destination pretraining 12/11/19, fine-tuning 24/26/26, tree 56. No further selection. The fixed 2024 development rehearsal and independent checkpoint/prediction/report reproduction passed, as did 92 rate tests and the required review. The v2 expanded rehearsal preserves the original player-only predictions exactly. Cumulative development compute is 1.383818h; final 3h untouched. Separate outcome-audit publication remains deferred, with its interface/rules frozen before test errors.

- Freeze primary/secondary roles and any additional test baselines or ablations before scoring. Do not infer a GRU win from the current near-tie.
- Pin eligibility, source/game classification, cohort masks, input schema, transforms, loss, clipping/conversion rules, seeds, model settings, checkpoint lineage, training durations/tree iterations and original-reference hashes.
- Select fixed final durations from development evidence and state the rule explicitly. The original Phase 5 ceiling-of-mean rule is a precedent, not an automatically adopted rate-model contract. Do not use 2025 early stopping.
- Freeze the primary rate metric, training-only scales, raw errors, seed aggregation, paired cluster-bootstrap procedure, coverage reporting and sensitivity analyses. Report mean seed errors rather than ensemble errors.
- Implement a separate final-refit/evaluation path. Historical builders protect reserved labels and the development runner has no final-test mode; the separate versioned final runner supplies that path. Verify the new path on synthetic/development data and review changes before use; preserve historical script/hash verification.
- Outcome labels must eventually pass the Stage 2 audit before scoring. Their collection and use remain deferred while the seal is in force.

**Gate:** executable, reviewed frozen contract and a verified runner that has not scored 2025.

## Stage 5. Refit and seal predictions

**Completed:** the user authorized refitting and 2025 input inference only. All five variants cover all 592 candidates (5,328 records), 14 checkpoints are saved, and checkpoint reloads plus an independent structural/hash audit pass. The final run used 0.006612h of the shared 3h budget. [Execution record and prediction seal](regular_season_rate_stage5_predictions.md). Outcomes remain unopened and test performance uncomputed.

After the preceding gates and explicit authorization for final refitting and input inference, refit on 2021–2024 transfer outcomes and same-school outcomes through 2024 only. Fit all transformations and evaluation scales within those training boundaries, initialize fresh models and use frozen durations. Verify checkpoint reloads, then save and hash predictions for all 592 candidates before joining test labels or calculating errors. Retain the three-hour final-refit/evaluation budget and account for failures/retries.

The current dataset has 894 complete transfer rate pairs, 897 GP-supervised transfer rows and 12,774 same-school rate pairs. Recompute these counts if an audited dataset revision is adopted. The 894 rate pairs are 63.7% more than the largest development training cohort of 546 pairs.

**Gate:** reproducible final checkpoints and immutable test predictions.

## Stage 6. Evaluate once and submit

**Audit/evaluation completed:** [saved results](regular_season_rate_stage6_evaluation.md). S: primary GRU 0.7000; secondary tree 0.7104; destination GRU 0.6968; destination tree 0.7057; persistence 0.8470. All declared paired 95% intervals include zero. One evaluation succeeded after independent audit approval, with no model/prediction changes. Reporting/submission polish remains pending.

- Score the frozen five-model lineup, retaining primary/secondary roles and the additional destination-context comparisons, on the same audited complete-rate-pair cohort. The 592 candidates are not a guaranteed rate-scoring sample; GP=0 has undefined rates and unknown GP stays unknown.
- Report position/target-balanced normalized rate MAE, raw count/game and yards/game MAE/RMSE, position/sample counts, seed variation, paired athlete/destination intervals and frozen coverage/source sensitivities. Keep verified GP=0 and auxiliary GP diagnostics separate.
- Regular-season rates are the sole primary endpoint. Rate × 12 is a 12-game pace, not a forecast of realized season totals. Any original-forecast comparison must preserve its independently frozen GP-conversion protocol and paired support.
- Keep matched architecture/pretraining results distinct from the expanded GRU search, and distinguish original totals, exploratory full-season rates and the revised regular-season benchmark. Include the negative weighting, workload-share and portal experiments.
- Preserve participation-selection, destination/position timing and repeated-development-selection limitations. Human comparisons require the existing source/cutoff/horizon audit and comparable targets.
- Finish tables, figures, case studies, reproduction instructions and the course report without revising model choices after test errors are revealed.

**Gate:** final results and reproducibility artifacts complete; manuscript/submission readiness remains pending final write-up and presentation work.
