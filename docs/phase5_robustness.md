# Phase 5 robustness and frozen model selection

**Planning update, November 10, 2026:** This is the preserved original totals benchmark. Complete the [regular-season rate revision R1–R5](regular_season_rate_plan.md) before final testing; the frozen contract below remains a historical reference. No original result or artifact is changed by that revision.

Completed November 9, 2026 using only the frozen 2023/2024 development folds. **2025 remains unevaluated.** The benchmark retains the [Phase 1 retrospective limitations](phase1_dataset.md): destination knowledge and historical position timing have not been independently certified.

## Reproduce

With the populated Phase 1 dataset and preserved Phase 2–4 runs:

```sh
LOKY_MAX_CPU_COUNT=1 .venv/bin/python -m unittest discover -s tests -p test_phase5.py -v
.venv/bin/python scripts/audit_phase5_humans.py
LOKY_MAX_CPU_COUNT=1 .venv/bin/python scripts/run_phase5.py run
.venv/bin/python scripts/run_phase5.py verify
.venv/bin/python scripts/summarize_phase5.py
```

The run requires a new output directory; use `--output-dir` for repeats. Pass the same directory as `--run-dir` to the summarizer. Both accept `--dataset-dir`. The [configuration](../config/phase5.json) records every source run and the latest cumulative-compute reference. For a repeat, copy that configuration, update `prior_run` to the latest completed run, and pass `--config`; include every intervening experiment in the cumulative compute chain. Training, verification and reporting are offline and add no dependency.

The existing [temporary locked environment](phase4_pretraining.md#reproduce) was used for verification: replace `.venv/bin/python` with `/private/tmp/cfb-phase4-venv/bin/python` and set `PYTHONPYCACHEPREFIX=/private/tmp/cfb-phase5-pycache` if the project environment has cloud placeholders.

The human audit reads preserved snapshot bytes and verifies their hashes. To retrieve fresh evidence into a **new** directory:

```sh
.venv/bin/python scripts/audit_phase5_humans.py --fetch \
  --audit-dir outputs/phase5/human_audit_repeat
```

Fetching uses the three planned Fantrax pages, the Internet Archive CDX index, and the latest successful capture before each cutoff. It records access failures explicitly. Set `human_audit` in a copied Phase 5 configuration to the resulting `audit.json`. Fresh retrieval can produce different evidence; it does not replace the frozen audit or authorize relaxing its matching/horizon rules.

## Selection and comparisons

Phase 5 verifies prediction hashes, exact held-out row order, and recorded per-target metrics for the selected configurations in all preserved runs. It includes the original baselines and matched-history matrix, both optimizer follow-ups, and the three chronological one-season regularization diagnostics. Fixed-epoch capacity diagnostics and random splits are excluded from selection. Those experiments remain exploratory evidence, not additional forward-validation estimates.

Within each variant, select the lowest mean normalized yards MAE across seeds and equally weighted development years. Source order, then the original configuration order, resolves exact ties. The original controlled matrix is reported separately from the expanded optimizer search. Best-per-variant optimizer comparisons can use different settings and do not isolate a single optimizer intervention; the earlier fixed-configuration Phase 4 comparisons retain that role. Robustness results do not retune or promote models.

| Selected neural model | Development score | Athlete-purged score |
| --- | ---: | ---: |
| One-season player-only MLP | 0.6396 | Not retrained |
| One-season destination-aware MLP | 0.6376 | Not retrained |
| Scratch player-only three-season MLP | 0.6441 | 0.6497 |
| Scratch destination-aware three-season MLP | 0.6431 | 0.6540 |
| Pretrained player-only three-season MLP | 0.6360 | 0.6353 |
| Pretrained destination-aware three-season MLP | 0.6396 | 0.6463 |
| Scratch player-only GRU | **0.6256** | 0.6601 |
| Scratch destination-aware GRU | 0.6325 | 0.6502 |
| Pretrained player-only GRU | 0.6305 | **0.6318** |
| Pretrained destination-aware GRU | 0.6384 | 0.6467 |
| Persistence | 0.7168 | 0.7120 |
| Constant position median (post hoc) | 0.6978 | 0.6976 |

Scores average seed errors, not predictions from an ensemble. The constant position median was added post hoc on November 10, 2026 (`scripts/constant_median_baseline.py`). It predicts each position's transfer-training median (purged training in the purged column, scored on purged scales like persistence). It beats persistence on the equal-year mean in both columns, though only through 2024; persistence is better in 2023 (0.6849 vs 0.7006 main, 0.6784 vs 0.6998 purged). The development champion is 10.4% below it. All model comparisons within an experiment share evaluation rows and scales. Purging refits the scales, so changes between the two columns combine changes in fitting and normalization; they are not direct estimates of the effect of athlete removal.

The selected scratch player-only GRU improves on persistence by -0.0912 (athlete interval [-0.1286, -0.0557]; destination interval [-0.1243, -0.0598]). Its sequence-versus-matched-MLP difference is -0.0185 (athlete [-0.0274, -0.0093]; destination [-0.0280, -0.0094]). Destination context changes its score by +0.0070, with both intervals including zero. Pretrained-minus-scratch player-only GRU is +0.0049, also with both intervals including zero after optimizer selection.

The original matrix remains unchanged: player-only GRU pretraining worsens the score by +0.0056, with athlete interval [0.0002, 0.0107]. Original and expanded-search results must not be conflated.

## Robustness protocol and findings

The athlete-purged sensitivity fixes the eight selected three-season configurations before retraining. It removes outer held-out athletes from both transfer and same-school corpora, including every duration-selection partition. It additionally removes internal transfer-validation athletes from internal training and pretraining. All feature/target transformations, evaluation scales, pretraining durations, checkpoints and transfer durations are refitted at the appropriate chronological boundary. Pretraining checkpoints are shared only for identical encoder/configuration/seed/boundary combinations.

The main-fold overlap is unchanged: 40/68 held-out athletes overlap transfer training in 2023/2024, and 261/321 overlap same-school pretraining. The purged fits have zero such overlap. Evaluating the main pretrained model on athletes absent only from transfer training is not presented as an unseen-player test.

Purging reverses the player-only GRU initialization ranking: pretrained-minus-scratch is **-0.0283**, with athlete interval [-0.0490, -0.0053] and destination interval [-0.0490, -0.0085]. This is a substantial sensitivity, especially in 2023, and limits any broad claim that scratch initialization is better. It does not change the declared development selection.

The matched complete-input analysis evaluates every existing model on the same 275/355 held-out rows in 2023/2024. It requires both most-recent player fields and all six destination fields, including derived volume/fraction. It does not require all three history seasons. This is an evaluation-only subset; no training sample or fitted transformation changes. The scratch player-only GRU scores 0.6831/0.7243 on this subset. These harder-cohort scores cannot be interpreted as the effect of imputation. Both grouped paired intervals are included in the report.

Reports also retain zero/one/two-or-more observed-history slices, athletes unseen in transfer training, athletes unseen in either corpus, position/count/yard MAE and RMSE, each development year and each neural seed. Sparse slices without all four positions have no primary score. Counts always retain their own units.

Uncertainty uses 1,000 paired cluster draws with seed 0, grouping either by athlete across years or by destination school across years. Each draw keeps equal position/year weighting and fixed scales. Undefined draws lacking a required cell are reported; the procedure fails if fewer than 95% are usable. All 1,000 draws were usable in the reported full-cohort comparisons. Intervals condition on selected configurations and exclude model-selection and sequential-tuning uncertainty. Two development years do not establish across-year generalization.

## Human projection audit

The source/version rules were checked against actual archived bytes, not article dates alone:

| Source | Publication evidence | Archived version before cutoff | Eligibility |
| --- | --- | --- | --- |
| [2023 quarterbacks](https://fantraxhq.com/2023-cff-quarterback-rankings-profiles-and-projections/) | June 28, 2023 | [June 28, 2023, 14:37:43 UTC](https://web.archive.org/web/20230628143743/https://www.fantraxhq.com/2023-cff-quarterback-rankings-profiles-and-projections/) | Horizon unverified; points/average ratios alone are insufficient |
| [2024 quarterbacks 13–24](https://fantraxhq.com/2024-cff-quarterback-rankings-and-projections-qbs-13-24/) | June 22, 2024 | [July 5, 2024, 11:33:46 UTC](https://web.archive.org/web/20240705113346/https://fantraxhq.com/2024-cff-quarterback-rankings-and-projections-qbs-13-24/) | Explicit 12-game horizon; passing yards available, attempts absent |
| [2023 receivers](https://fantraxhq.com/2023-cff-wide-receiver-rankings-profiles-and-projections/) | July 14, 2023 on the current page | No pre-cutoff capture returned by the queried index | Version and horizon unverified |

All three are by John Laub. Snapshot bytes, retrieval times, URLs, archive timestamps, SHA-256 hashes, matching evidence and exclusions are preserved under `outputs/phase5/human_audit/`. The 2024 table is matched by unique exact normalized full name and the destination in its archived profile heading; fuzzy matches and unverified aliases are excluded. The audited Phase 1 source file supplies the eligible identity/school mapping and its hash is checked. No outcome is used to decide coverage.

Only **Will Howard, Ohio State** matches the eligible 2024 transfers: 1/108 QBs for yards and zero covered players for other year/position/target cells. His human forecast is 2,800 passing yards. On this identical one-player subset, yards MAE is 60.0 for the human, 895.3 averaged over the frozen scratch GRU seeds, and 217.0 for persistence. Attempts are unknown, not zero. One athlete supports no sampling interval or general human-versus-model conclusion; the four-position primary score is unavailable. Missing archived versions, insufficient horizon evidence and missing eligible identities are recorded as coverage limitations.

## Frozen final-test contract

`outputs/phase5/development/frozen_contract.json` freezes all selected baseline and required-matrix settings, source hashes, eligibility, feature/preprocessing rules, seeds, human-source/matching/coverage rules, and per-seed training durations. It is tied to the Phase 5 run and unchanged flat-data hash `95860328e64e64c3e078f7178f875648c02031e94e832dc5171b36c1d96c5264`.

The development champion is a **player-only GRU, width 48**, learning rate 0.001, encoder multiplier 0.1, and weight decay 0.1. Frozen transfer durations for seeds 0/1/2 are **58/56/48 epochs**. For every selected stochastic model, round the mean of its two development-fold durations up to an integer. Pretraining duration uses the same rounding rule over its four internal/outer development-boundary refits. Deterministic tabular models use seed 0; neural models retain seeds 0/1/2.

Phase 6 must refit from scratch on 2021–2024 transfer outcomes, use same-school outcomes through 2024 only for neural transformations/pretraining, refit destination moments on transfers only, and use the frozen durations without early stopping on 2025. Final evaluation scales come from the full 2021–2024 transfer training cohort. Apply the same human contract to pre-cutoff 2025 versions without revising it based on outcomes. The final compute allowance remains three hours.

## Artifacts, compute and verification

The ignored development directory contains:

- `declared_contract.json`: model choices/durations written before sensitivity training.
- `run.json`, `predictions.jsonl`, `checkpoints/`, `pretraining/`: training evidence, exact purged partitions, lineage and predictions.
- `report.json`, `summary.md`: reproducible selected and original-matrix comparisons, complete-input intervals, history/position/target/seed slices, capacity and compute.
- `frozen_contract.json`, `verification.json`: Phase 6 contract and verification hashes.

The pilot estimated a conservative 1.1168-hour sensitivity ceiling with a two-times margin. This run brings recorded cumulative development usage to **0.3112 CPU hours** of 12; cumulative pilot usage is **0.001170 hours** of its separate 0.5-hour allowance. Selected networks range from 3,240 to 14,168 parameters. Per-model selected transfer steps/time and separate pretraining training logs are preserved; selected-fit totals do not include rejected configurations.

All **52 repository tests pass**. All **48 new transfer checkpoints** reproduce predictions and metrics exactly; all **36 new pretraining checkpoints** pass corpus, nested temporal-boundary, preprocessing, manifest and transfer-lineage checks. Existing source predictions are verified by hashes, held-out IDs/order and recorded metrics; older cloud-placeholder checkpoints are not reread by Phase 5. The dataset loader continues to exclude reserved 2025 rows before validation/model code.

Older artifacts repeat large corpus-ID lists and training records. The new report keeps compact references to source fits; consolidating identical partition manifests would further reduce artifact size without changing the experiment. No source artifacts or dataset files were replaced.
