# R5 v2: destination-context comparisons

Amended December 2, 2026 at the user's request, before any 2025 outcome access or predictions. This is the current frozen test plan: [`config/regular_season_rates_final_v2.json`](../config/regular_season_rates_final_v2.json), executed by [`scripts/run_rates_final_v2.py`](../scripts/run_rates_final_v2.py). It supersedes the [v1 freeze](regular_season_rate_final_evaluation.md). The v1 config, runner, rehearsal and verification artifacts are preserved and hash-pinned by v2.

**Stage 6 update (December 3, 2026):** [2025 outcomes are audited and all five variants have been evaluated once](regular_season_rate_stage6_evaluation.md), using the [unchanged Stage 5 predictions](regular_season_rate_stage5_predictions.md). The seven audit gates pass without waivers; 432 positive-GP rate pairs support scoring. Models, seeds, settings, roles and predictions remain fixed. The contract and Stage 4 evidence below preserve the freeze before outcome evaluation; no test-driven revision is permitted.

## Frozen test lineup

| Role | Model | Destination context | Seeds | Transfer epochs / tree iterations |
| --- | --- | --- | --- | --- |
| Primary | Tuned pretrained GRU, player-only c8 | No | 0/1/2 | 66/84/88 epochs |
| Secondary | Boosted tree, player-only R3 c2 | No | 0 | 42 iterations |
| Additional comparison | Tuned pretrained GRU, destination c7 | Yes | 0/1/2 | 24/26/26 epochs |
| Additional comparison | Boosted tree, destination R3 c1 | Yes | 0 | 56 iterations |
| Baseline | Persistence | No | 0 | None |

These are five model variants and nine model/seed predictions for each candidate. All will predict every one of the same 592 candidates; later rate scoring uses their common audited complete-rate-pair cohort. Save and seal all 5,328 prediction records before joining outcome labels.

The destination GRU uses its previously adopted tuning c7: width 48, learning rate 0.001, weight decay 0.1, encoder LR multiplier 0.1. Its **own base-c1 player encoder** uses width 48, learning rate 0.001, weight decay 0.01, with pretraining durations **12/11/19** epochs. The destination tree uses the R3-selected c1: **7 leaves, L2=10**. The player-only models keep the v1 recipes and durations, including base-c2 pretraining 30/24/44.

The same ceiling-of-mean duration rule applies, using only existing chronological development evidence:

- Destination encoder, seeds 0/1/2: ceil(mean(`[14,8,8,18]`))=12; ceil(mean(`[12,5,5,22]`))=11; ceil(mean(`[26,17,17,15]`))=19. These are the internal/outer 2023/2024 base-c1 durations.
- Destination fine-tuning: the two c7 outer durations are `[28,19]`, `[34,18]`, `[29,22]`, giving 24/26/26.
- Destination tree c1: `[87,24]`, giving 56. Its predictions and durations are identical across the three historical seeds, so retain deterministic seed 0.

The new config records source checkpoint lineage and pins the existing R3/tuning runs and reports. No new settings are selected and no additional tuning candidates are tried. Preserve the existing search accounting: 12 settings per GRU variant and three per tree variant, with earlier interventions reported separately.

## Destination inputs and training

Destination context means the destination team's **previous-season** net passing yards, pass attempts, rushing yards, rushing attempts, play volume and pass fraction, plus observation masks. It uses the existing lagged dataset fields; for 2025 candidates these describe 2024, under the August1 00UTC cutoff. There are no newly collected destination features or new roster/portal features.

For both GRUs, history and target moments are fitted on the permitted same-school corpus. Destination moments are fitted on transfer training only. Same-school pretraining is always player-only: the destination GRU gets its base-c1 encoder/position/missing-history weights, then fresh destination/fusion/heads and a fresh c7 optimizer. For trees, all moments use transfer training, with context enabled only for the destination tree. Missing context retains its existing masks and never removes a prediction row.

Final training still uses transfer outcomes2021–2024 (894 complete rate pairs, 897 GP labels) and same-school outcomes2014–2024 (12,774 rate pairs). The original rates-v2 labels/training partitions and the audited `reserved-history-v3` inputs are hash-pinned. Every original non-history field, including destination values and masks, must match the reserved input artifact exactly. The existing acceptance waivers apply only to their historical training-label hash.

## Metrics, comparisons and outcome gate

Use the [v1 endpoint, masking, scaling, loss, clipping, coverage, sensitivity, audit and seal rules](regular_season_rate_final_evaluation.md), with the v2 config hash as `protocol_sha256` in the eventual accepted outcome audit. GP remains auxiliary; rate×12 remains a display-only 12-game pace. All five models use identical accepted outcome cohorts and training-only evaluation scales. Report each model's mean seed errors and seed variation; never score an averaged-prediction ensemble.

Retain the declared primary-minus-secondary paired athlete/destination cluster intervals. Add **destination-GRU minus player-GRU** and **destination-tree minus player-tree** intervals under the same procedure: 1,000 draws, RNG seed 0,95% percentile intervals, fixed training scales and equal-position weights. These additional comparisons are descriptive and have no multiplicity adjustment. They compare each variant's selected pipeline; their different hyperparameters and durations mean they do not isolate the effect of context alone. They do not promote a new primary or reopen selection after test errors.

The independent 2025 outcome audit and its outcome-only publication remain deferred. Its acceptance rules, validation support/agreement requirements, exact candidate-ID join and required evidence are the v1 rules, now bound to the v2 protocol hash. Evaluation requires a v2 prediction seal covering all five models and their seeds. The exclusive once-only evaluation marker and three-hour final budget apply to the whole expanded lineup.

## Verification and reproduction

For a new checkout, start with the [running and reproduction guide](reproduction.md) and obtain the frozen artifact bundle. Use Python 3.12.5 and the locked environment from the repository root. Checkpoint/result reproduction is read-only through `scripts/reproduce_release.py`; the optional commands below train a fresh development rehearsal:

```sh
uv sync --locked --python 3.12.5
LOKY_MAX_CPU_COUNT=1 uv run --locked python -m unittest discover -s tests -p 'test_rate_final*.py'
LOKY_MAX_CPU_COUNT=1 uv run --locked python scripts/run_rates_final_v2.py check
LOKY_MAX_CPU_COUNT=1 uv run --locked python scripts/run_rates_final_v2.py rehearse \
  --output-dir outputs/reproduction/retrained-2024
LOKY_MAX_CPU_COUNT=1 uv run --locked python scripts/run_rates_final_v2.py verify \
  --output-dir outputs/reproduction/retrained-2024
```

The 2024 rehearsal uses the fixed durations, with all training before 2024. Verification recomputes every model's training transforms/scales, verifies recipes/durations/corpus lineage, and reproduces checkpoints, predictions and the full report. It must also retain the original player-only and persistence predictions exactly. The shared development ledger continues from the v1 rehearsal's 1.377670562h, with a 12h limit. All final refit/prediction/scoring remains within the original 3h limit. Retry attempts require a fresh output directory and `--prior-run` pointing to the immediately previous attempt; never reset the ledger.

The synthetic suite reuses the v1 seal, identity, unknown/zero-GP, exact-prediction coverage and once-only scoring checks. Added tests verify destination training moments, actual context feature sensitivity, the base-c1 lineage, separate pretraining/transfer context flags and rejection of wrong destination settings. The required independent code review passed before rehearsal. The focused suite passes 25 tests and the full rate suite passes 92. The 2024 rehearsal and independent verifier reproduce all checkpoints, training metadata, predictions and the complete report. It generates 4,131 development prediction records; all 2,295 original primary/secondary/persistence records match v1 exactly. The added rehearsal uses 0.006148h, bringing cumulative development compute to **1.383818h**. At that Stage 4 rehearsal, the final 3h budget was untouched and both 2025 inference/evaluation flags were false. The Stage 5 update above records the subsequent authorized prediction run.

Evidence: `outputs/regular_season_rates/finalization/stage4_destination_2026_12_02/{readiness.json,rehearsal/run.json,rehearsal/verification.json}`. Current contract SHA256: `2c0552988de217708ccb731d02d6d6771ade707c15921b29ad78e4dc0eb69a46`; rehearsal run SHA256: `97535825634087ad2f7c8355957b56795313ed549af7b25ec9ebb8bf1b77adae`. Original v1 hashes still match. The broader tests retain the previously documented ResourceWarning from the preserved historical R4 reader; all tests pass.
