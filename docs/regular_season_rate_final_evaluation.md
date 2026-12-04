# R5 frozen model and evaluation contract

**Superseded before test access:** the user-approved [R5 v2 amendment](regular_season_rate_final_evaluation_v2.md) adds destination-context GRU/tree comparisons. This page preserves the v1 freeze and evidence; use v2 for the current lineup and runner.

Frozen December 2, 2026 in Stage 4. The executable contract is [`config/regular_season_rates_final.json`](../config/regular_season_rates_final.json); the separate runner is [`scripts/run_rates_final.py`](../scripts/run_rates_final.py). Historical scripts, datasets, contracts and results remain unchanged. This contract follows the [Stage 1 reconciliation](regular_season_rate_stage1_audit.md), [Stage 2 history audit](reserved_player_history_audit.md) and [negative Stage 3 augmentation experiment](regular_season_rate_augmentation.md).

**The 2025 outcomes and performance remain sealed.** Stage 4 checks redacted input artifacts and uses synthetic/development data only. Final fitting, 2025 predictions, outcome collection and scoring require subsequent authorization. The runner's explicit release flag records that deliberate transition; running Stage 4 does not authorize it.

## Model choices and fixed durations

| Role | Model | Settings | Seeds | Final duration |
| --- | --- | --- | --- | --- |
| Primary | Unaugmented pretrained player-only GRU, tuning c8 | Width48, LR0.0003, decay0.1, encoder LR×0.1 | 0/1/2 | Transfer66/84/88 epochs |
| Encoder pretraining | Same-school base GRU c2 | Width48, LR0.0003, decay0.01 | 0/1/2 | 30/24/44 epochs |
| Secondary | Player-only boosted tree, R3 c2 | 15 leaves, L2=10 | 0 | 42 iterations |
| Additional baseline | Frozen persistence rule | Most recent observed historical rate/GP; otherwise transfer-training position median | 0 | No optimization |

Adopt the ceiling of the arithmetic mean of the applicable development durations, separately by seed. The fine-tuning values average the two c8 outer-transfer durations. Pretraining averages the four base-c2 durations (internal/outer for 2023/2024): seed0 `[43,25,25,26]`, seed1 `[27,23,23,22]`, seed2 `[35,47,47,47]`. Tree iterations average `[56,28]`; all three historical tree seeds have the same duration and predictions, so retain deterministic seed0. The runner recomputes the duration evidence and fails if it differs from the contract. There is no final early stopping, new grid or augmentation.

The GRU's development S=0.6978 and tree's S=0.6989 are a near-tie after unequal search. GRU loses 2023 and wins 2024. Stage 3 added three fixed augmentation treatments at the adopted configuration, with none qualifying. Preserve the earlier 12-settings-per-GRU-variant versus three-settings-per-tree-variant accounting and the separately reported historical feature/weighting/label experiments. These are repeated development selections, not independent confirmation.

No additional test ablations or original-totals test forecasts are scheduled. Their existing development comparisons and independently frozen GP conversion stay historical context. The original Phase 5 contract hash is pinned for lineage; it does not supply final rate settings or durations.

## Data, training and predictions

Use the original rates-v2 frozen 2025-fold partitions: 1,207 eligible transfer rows from 2021–2024, including **894 complete rate pairs and 897 GP labels**, and 17,860 same-school rows from 2014–2024, including **12,774 complete rate pairs**. Supervision requires an accepted GP label, retaining three transfer GP=0 examples with undefined rates. Unknown participation stays unknown. The original labels-v3 accepted-label hash and its explicitly recorded training waivers remain unchanged; those waivers do not extend to a new outcome artifact.

The 592 candidate IDs, positions and eligibility remain the frozen retrospective-v1 cohort. Integrate only the separately audited `reserved-history-v3` flat input history and masks, keyed by exact example ID. All non-history fields must match the original redacted row, and every formerly accepted history value must survive exactly. Validate every reserved row, assert entirely masked outcomes, and retain all candidates regardless of missing histories. The contract pins the original and overlay manifests/flat files and the Stage 2 verification. It reads neither raw phase1 outcomes nor unredacted 2025 source records.

Prediction cutoff is August1 00UTC of the outcome year. Inputs contain three calendar seasons at offsets −3/−2/−1, each with count, yards, GP and derived rates plus masks, roster flags and offset; models also use position and missing-history handling. Both selected models are player-only. The CFBD regular horizon includes conference championships and excludes bowls/playoffs. GP cap14 is the preseason schedule rule, not a realized-season estimate.

Fit GRU history/target moments by position on the permitted same-school corpus, and tree moments on transfer training only. GP uses log1p. Start fresh base-c2 pretraining, transfer only player encoder/position/missing-history weights, then initialize fresh fusion/heads and optimizer at c8 settings. Fine-tune all layers with masked Huber delta1 and target weights `[0.5,0.5,0.1]`, batch64, at most100,000 parameters. CPU threads1, deterministic Torch, and the locked environment are required. The runner checks Python/NumPy/Torch/scikit-learn versions against the contract and pins `uv.lock`.

Count/G predictions are clipped below at zero; yards/G is unbounded; GP uses expm1 clipped to [0,14]. **Rate×12 is only 12-game pace**, not realized totals or a separately scored endpoint. Save all checkpoints, settings, fitted moments, training records and scales. Independently reload checkpoints twice and compare predictions exactly. Publish all five model/seed predictions per candidate and hash them before any label join. An immutable prediction seal binds the run, contract, prediction file and candidate count. Output directories/files are exclusive; previous artifacts cannot be overwritten.

## Frozen reporting

The sole primary endpoint is the equal-position/equal-target mean normalized rate MAE: four positions × count/G and yards/G, divided by transfer-training position standard deviations (ddof0) on complete accepted rate pairs. Average seed errors, not predictions. Report each seed's raw rate MAE/RMSE and GP MAE, the mean S and population seed-score SD. All models share the same outcome cohort. GP diagnostics include verified GP=0; rate scoring requires positive verified GP and both accepted numerators. Primary scoring fails without all four positions.

Report paired primary-minus-secondary 95% percentile intervals using 1,000 cluster-bootstrap draws, RNG seed0, separately by athlete and destination school. Resample paired seed-mean absolute normalized errors, retaining equal position weights and fixed training scales. At least95% of draws must support all position cells, otherwise fail. These intervals condition on the selected models and exclude repeated-tuning uncertainty.

Freeze sensitivities without refitting: exclude numerator-disagreement rows from rate scoring and from training evaluation-scale estimation; restrict to at least one or all three verified history GP slots; and score each accepted outcome verification tier with the original all-accepted training scales. Unsupported sensitivities report null, counts and an explicit support flag. Publish candidate/GP/rate-pair counts by position, history-GP depth0/1/2/3 and outcome tier. Never choose a model, filter candidates or revise acceptance from test errors.

## Deferred outcome-audit interface

The existing collectors do not yet publish the final runner's accepted 2025 outcome bundle. **That integration and the independent 2025 audit are future work**, after the user releases outcome collection; Stage 4 freezes the interface and acceptance rules without collecting outcomes. Use the pinned `participation_acceptance.json` horizon/identity/numerator/zero-GP rules, with StatCrew disabled. Reuse existing reviewed source and name-alias methods; record any new source/identity method as a protocol amendment before model errors are accessible.

Freeze validation on candidate school/seasons in 2025: postseason-team true/false strata, five school/seasons per stratum in the existing deterministic hash order, then deterministic top-ups. Require the original minimum counts (300 total,20 GP1–3,20 with no label production,50 GP≥12,100 postseason-team) and ≥98% exact agreement; investigate every discrepancy and review systematic causes across affected records. Independently audit every accepted GP=0 against a matched roster and every regular-game participation list; nonzero production contradicts GP=0. Unresolved identities, horizons and sources remain masked and counted. There is no minimum coverage quota beyond required primary position support and independent validation support.

A later reviewed audit manifest must bind:

- `protocol_sha256`: this final config's hash; `acceptance_sha256`: the pinned participation acceptance config.
- `gates`: exactly the seven names in `required_outcome_gates`, each boolean true; `waivers`: empty; `outcomes_used_for_model_selection`: false.
- `evidence_sha256`: a nonempty mapping of local independent audit evidence paths to hashes, including validation selection/results, source/horizon/identity/numerator review and every zero-GP audit.
- `labels_path` and `labels_sha256`: an outcome-only JSONL with exactly the original 592 IDs, including unknown rows.

Each outcome record contains exactly `example_id`, `targets`, `target_mask`, `totals`, `totals_mask`, `numerator_disagreement`, `verification_tier`. Enabled observed-GP tiers are `game_level`, `season_minus_verified_postseason`, `season_no_postseason`; an unknown tier may describe a fully unknown GP. The join cannot replace a feature, position or identity. It validates integer bounded GP, masks, zero-GP rules and rate=CFBD regular numerator/positive verified GP. The manifest is an explicit acceptance handoff: its independent evidence must be reviewed before evaluation; merely writing true booleans is not an audit.

Evaluation requires the already sealed final predictions and this separately accepted manifest. An exclusive `evaluation_started.json` is written before loading outcome values. It remains after errors, preventing silent retries. Report failures and preserve their ledger for review rather than rescoring. A successful `evaluation_ledger.json` explicitly records test evaluation; the immutable original prediction run continues to state that no outcomes were evaluated when predictions were sealed.

## Stage 4 verification and commands

From the repository root with the `uv.lock` environment (the local `.venv` has unavailable cloud-backed files; Stage 4 uses the complete locked environment at `/private/tmp/cfb-stage3-venv`):

```sh
LOKY_MAX_CPU_COUNT=1 /private/tmp/cfb-stage3-venv/bin/python -m unittest discover -s tests -p 'test_rate_final.py'
LOKY_MAX_CPU_COUNT=1 /private/tmp/cfb-stage3-venv/bin/python scripts/run_rates_final.py check
LOKY_MAX_CPU_COUNT=1 /private/tmp/cfb-stage3-venv/bin/python scripts/run_rates_final.py rehearse \
  --output-dir outputs/regular_season_rates/finalization/stage4_2026_12_02/rehearsal
LOKY_MAX_CPU_COUNT=1 /private/tmp/cfb-stage3-venv/bin/python scripts/run_rates_final.py verify \
  --output-dir outputs/regular_season_rates/finalization/stage4_2026_12_02/rehearsal
```

Rehearsal uses the frozen final durations on the 2024 development fold (training strictly before2024), not 2025. It adds no candidate and does not reopen model selection. Verification independently recomputes training transforms, scales and corpus metadata, validates every saved neural epoch/step/settings record and tree settings, reloads all fitted models, and reproduces predictions and the complete report exactly.

Charge fitting, inference and reporting wall time to the shared development ledger (12h); final refit/prediction/scoring share3h. Each attempted fit writes `run.json` even on interruption. A retry needs a new output directory and `--prior-run PATH/TO/PREVIOUS/run.json` to carry every failed/completed attempt forward; do not restart from Stage 3's ledger after a failed rehearsal. The first real final refit starts final hours at zero. A crash that prevents ledger finalization requires explicit accounting before retry.

The future commands are `refit --release-test-seal --output-dir NEW_DIRECTORY` and, after its prediction seal and accepted independent audit, `evaluate --release-test-seal --output-dir SAME_DIRECTORY --outcome-audit ACCEPTED_MANIFEST`. **Neither command was run in Stage 4.**

Stage 4 completed: all 11 focused final-runner tests and all 78 `test_rate_*.py` tests pass. Required independent review found no remaining blocking findings. The 2024 rehearsal fitted three fresh encoders, three fine-tuned GRUs and one three-target tree, wrote five prediction records per development candidate (including persistence), and reproduced checkpoints, training metadata, predictions and the full report exactly. Its scores are procedural diagnostics and do not change selection.

The rehearsal used 0.004452h, taking cumulative development compute from 1.373219h to **1.377671h**; the final 3h budget is untouched. The local evidence is `outputs/regular_season_rates/finalization/stage4_2026_12_02/rehearsal/{run.json,predictions.jsonl,report.json,verification.json}`. Contract SHA256: `4150fecb633b5ee4f0d73d7f1916d6aaa591d27eb8cf756d36aaa600b53146d2`; rehearsal run SHA256: `81d5c677d7a6b6f281113e57b32775974ccb469f177bb99e9f42d709ca955d44`. Both 2025 outcome evaluation and prediction-generation flags are false.

The broader tests emit the existing unclosed-file ResourceWarning from historical `run_rates_r4.py`; all pass. That hash-pinned historical reader could use a context manager in a separately versioned future cleanup; it is preserved here.
