# Phase 2 development baselines

Completed October 20, 2026 on the frozen [retrospective-v1 dataset](phase1_dataset.md), with zero API requests. Persistence, ridge regression, histogram gradient boosting, and compact MLPs were evaluated on the same 342 transfers in 2023 and 459 in 2024. Each learned family compares one versus three calendar seasons and player-only versus destination-aware inputs. **2025 has not been evaluated.**

## Reproduce

From the repository root, with the Phase 1 data already built:

```sh
uv sync --locked
LOKY_MAX_CPU_COUNT=1 .venv/bin/python -m unittest discover -s tests -v
LOKY_MAX_CPU_COUNT=1 .venv/bin/python scripts/run_phase2.py pilot --output-dir outputs/phase2/pilot
LOKY_MAX_CPU_COUNT=1 .venv/bin/python scripts/run_phase2.py development --output-dir outputs/phase2/development
.venv/bin/python scripts/summarize_phase2.py
```

Training requires new output directories, so use different `--output-dir` paths for another run and pass that pilot's `pilot.json` with `--pilot`. Summarization accepts `--run-dir`. No command downloads data. NumPy, scikit-learn, and PyTorch provide training, and threadpoolctl controls numerical threads; the audit and dataset builders still use the standard library. The lockfile records exact installed versions. `LOKY_MAX_CPU_COUNT=1` explicitly limits scikit-learn's CPU discovery inside restricted environments; the runner also limits native numerical threads and PyTorch to one CPU thread.

The runner verifies the Phase 1 flat-file hash, drops reserved 2025 rows before constructing any model partition, enforces chronological partition boundaries, and requires a matching throughput pilot. Missing core inputs, inconsistent masks, unobserved fitted feature columns, nonfinite predictions, invalid evaluation scales, parameter-cap violations, and expired compute budgets raise errors. Existing training results are never overwritten.

## Frozen modeling choices

The ordered search is [`config/phase2.json`](../config/phase2.json), frozen before the development run. Each family has three configurations. Settings are selected separately for each input/context variant by the equal-year average of the primary position-balanced normalized yards MAE. Exact ties select the first listed configuration. MLP and boosted-tree scores average seeds 0/1/2; ridge is deterministic and runs once. The trees produced identical predictions across these seeds on this small dataset.

- **Persistence:** Carry forward the most recent observed value for each target within three prior calendar seasons. When that target has no observed history, the estimator is explicitly defined as the transfer-training position median. This missing-history estimate is part of the baseline definition; unknown history never becomes verified zero. The fitted medians are saved.
- **Ridge:** Two pooled regressions, one per standardized count/yard target, with position indicators. The ordered penalties are 1, 10, and 100. Feature and target moments use transfer-training rows only.
- **Boosted trees:** Two pooled, position-conditioned histogram gradient-boosted regressions. Leaf counts are 3, 7, and 15, with L2 regularization 10 and otherwise scikit-learn defaults. Fit up to 200 iterations on internal training, select the earliest minimum primary yards score on the chronological internal validation year, and refit for that duration on all outer training rows. Built-in random validation is disabled. Feature and target moments use transfer training only.
- **MLP:** Two player-encoder layers, an optional one-layer destination encoder, a fusion layer, and four position-specific count/yard heads. ReLU activations, hidden sizes 32/64, AdamW, learning rates 0.001/0.0003, weight decay 0.01, and batch size 64. An explicit learned vector represents histories with no observed count or yard value. Heads preserve position identity for these examples. Networks have at most 15,496 parameters, below the 100,000 cap.

Tabular models share coefficients/tree structure across positions, with separate position-specific target normalization and position indicators; the MLP shares its representation and selects a separate position head. This avoids fitting independent small position datasets. School and athlete IDs, names, outcome years, source paths, and outcome evidence are never predictors.

History features preserve ordered calendar slots, each count/yard observation mask, roster-presence/verification flags, and offsets. The one-season model uses only offset -1. Destination inputs contain the six frozen prior-season fields and their masks. Missing feature values are imputed to their fitted position/column mean (zero after standardization); observed constant columns use unit scale. Observation flags distinguish these imputations from verified zeros. Destination means/scales use only the appropriate transfer-training partition.

For the MLP, player-feature and position-target means/scales use the permitted same-school training corpus, shared with the planned pretraining comparison. For internal duration selection this corpus ends before the internal validation season; for outer refits it ends before the outer validation season. No representation weights are pretrained in Phase 2. Destination preprocessing remains transfer-training-only. The saved preprocessing identifies each fitting partition and fingerprints its exact example IDs without repeating thousands of IDs in every log.

MLP loss is Huber with delta 1 in standardized target units, averaged over observed count and yard entries with equal entry weights. Training rows retain their empirical position frequencies; the evaluation score balances positions. Early stopping selects the earliest minimum primary normalized yards MAE on the last training season, with patience 20 and at most 200 epochs. The outer model starts from the same fixed seed and trains for that selected duration on all outer training rows. Outer validation never chooses epoch counts. Predictions constrain counts to be nonnegative; yards can remain negative.

## Development results

Lower scores are better. These are seed-averaged scores for the selected configuration of each variant, not ensemble forecasts.

| Model | 2023 | 2024 | Equal-year mean |
| --- | ---: | ---: | ---: |
| Persistence | 0.6849 | 0.7487 | 0.7168 |
| Constant position median (post hoc) | 0.7006 | 0.6951 | 0.6978 |
| Ridge, one season, player | 0.6352 | 0.6885 | 0.6618 |
| Ridge, one season, destination | 0.6192 | 0.6773 | 0.6483 |
| Ridge, three seasons, player | 0.6237 | 0.6821 | 0.6529 |
| Ridge, three seasons, destination | 0.6164 | 0.6753 | 0.6459 |
| Boosted tree, one season, player | 0.6373 | 0.6892 | 0.6633 |
| Boosted tree, one season, destination | 0.6410 | 0.6927 | 0.6669 |
| Boosted tree, three seasons, player | 0.6303 | 0.6866 | 0.6584 |
| Boosted tree, three seasons, destination | 0.6242 | 0.6883 | 0.6563 |
| MLP, one season, player | 0.6328 | 0.6463 | 0.6396 |
| MLP, one season, destination | 0.6267 | 0.6497 | **0.6382** |
| MLP, three seasons, player | 0.6654 | 0.6417 | 0.6536 |
| MLP, three seasons, destination | 0.6355 | 0.6590 | 0.6472 |

The one-season destination-aware MLP is about 11% below persistence on the development score. Its selected hidden size is 32, learning rate 0.001, and weight decay 0.01. Its selected refit epochs for seeds 0/1/2 are 35/37/38 for 2023 and 17/27/15 for 2024. Seed score standard deviations are 0.0042 and 0.0025 respectively.

The constant position median gives every held-out player their position's transfer-training median. It was added post hoc on November 10, 2026 (`scripts/constant_median_baseline.py`, same scoring code and scales). It beats persistence on the equal-year mean only because persistence is much worse in 2024; persistence is better in 2023. The selected MLP is only 8.5% below the constant.

Destination gains are mixed. For the one-season MLP, destination minus player-only is **-0.0014**, with a paired athlete-bootstrap 95% percentile interval **[-0.0105, 0.0080]**. For the three-season MLP it is -0.0063 [-0.0216, 0.0094]. The one-season ridge comparison is -0.0136 [-0.0236, -0.0031], while boosted-tree context gains vary by history length. Three-season versus one-season destination-aware MLP is +0.0091 [-0.0098, 0.0279]. Extra history and destination context have not established a consistent improvement across models.

Intervals use 1,000 paired resamples of athletes across both development seasons, preserving all records for each sampled athlete, the fixed evaluation scales, and equal position/year weights. Errors are averaged over seeds before resampling, which preserves the seed-averaged MAE estimand. These are development analyses conditional on configuration selection, with no adjustment for selection uncertainty or multiple comparisons. They do not establish final-test gains or causal destination effects.

The best aggregate model can still regress for a position. Below are seed-mean errors for the one-season destination-aware MLP; counts mean QB attempts, RB carries, and WR/TE receptions.

| Season | Position | Count MAE | Count RMSE | Yards MAE | Yards RMSE |
| --- | --- | ---: | ---: | ---: | ---: |
| 2023 | QB | 98.50 | 129.54 | 746.78 | 961.72 |
| 2023 | RB | 47.01 | 57.21 | 240.45 | 295.04 |
| 2023 | WR | 15.42 | 19.74 | 215.98 | 279.50 |
| 2023 | TE | 8.85 | 12.09 | 104.23 | 141.80 |
| 2024 | QB | 105.21 | 129.89 | 794.37 | 986.73 |
| 2024 | RB | 48.55 | 60.19 | 254.80 | 310.80 |
| 2024 | WR | 13.18 | 17.08 | 184.81 | 240.17 |
| 2024 | TE | 7.72 | 10.58 | 95.63 | 130.89 |

For example, 2023 TE yards MAE is worse than persistence's 94.72 despite the aggregate gain. The one-season MLP retains all 66/104 cases with no observed input history in 2023/2024. With a three-season window, those counts are 47/73; one observed season has 56/87 cases and two-or-more has 239/299. Depth here means any observed count/yard value in a calendar slot, rather than the Phase 1 complete-pair depth. `diagnostics.json` reports raw count/yard errors separately for these groups and every selected model/seed. Empty groups have zero rows and no manufactured score.

## Compute and artifacts

The pilot measured five epochs each for a 64-unit MLP and GRU on player-only same-school training and destination-aware transfer training, using only 2022-or-earlier outcomes. The current process reported no available MPS or CUDA accelerator, so this run deliberately used one CPU thread. The pilot's two-times-margin estimates were 0.075 hours for the Phase 2 neural epoch ceiling, 1.223 hours for the required MLP/GRU development matrix, and 0.077 hours for its final refit. Estimates remain planning values; validation overhead and later implementation changes can alter them.

The full Phase 2 run took **33.29 seconds / 0.00925 CPU device-hours**. It contains 170 outer prediction records at the fit level: two persistence folds, 24 ridge fits, 72 boosted-tree fits, and 72 MLP fits. Each tree/MLP fit additionally selects duration using an internal fit. The pilot took 1.38 seconds. All of this is below the existing limits; later phases must account for this consumption within the shared development budget. The pilot's GRU weights are discarded and do not constitute a Phase 3 forecasting experiment.

Ignored local outputs under `outputs/phase2/` include:

- `pilot/pilot.json`: hardware, timings, optimizer steps, parameter counts, source/config hashes, and estimates.
- `development/run.json`: every configuration/seed/fold metric, internal learning curve, selected duration, fitted preprocessing moments, partition fingerprints, checkpoint hashes, selected variants, and paired comparisons.
- `development/predictions.jsonl`: predictions with exact example IDs and model/configuration/seed keys.
- `development/checkpoints/`: PyTorch state dictionaries with settings/preprocessing, and pickled scikit-learn models/preprocessors. Reload pickle files only from trusted runs.
- `development/summary.md` and `diagnostics.json`: score/comparison tables and per-position/history-slice errors.

The frozen flat data SHA-256 is `95860328e64e64c3e078f7178f875648c02031e94e832dc5171b36c1d96c5264`; the Phase 2 configuration SHA-256 is `e2fcfcb1c3474ec358bf1e4f0ea9821064f6f4dc959a3836a523b2732500b021`. Model/data/config/script hashes and dependency versions are recorded with the run. Generated data, predictions, checkpoints, and outputs remain outside Git.

[Phase 3's scratch GRU](phase3_sequence.md) is now complete with matched history/context and the same fold-local transformations/loss/selection rules. It improves over the three-season MLPs but leaves the best overall Phase 2 baseline unchanged. [Phase 4 pretraining](phase4_pretraining.md) is also complete and does not improve the best development score. Phase 5 robustness and the frozen Phase 6 final test remain outstanding. Historical positions and destination timing remain unverified; all results retain the Phase 1 retrospective limits.

## Follow-up: bias-reduction diagnostic

A subsequent [capacity and training-duration diagnostic](mlp_bias_diagnostic.md) tested longer training, removal of weight decay, and a 128-unit network on the same development folds. Training error fell from 0.6221 to as low as 0.2238, while development error worsened from 0.6382 to 0.8687. The original MLP remains the baseline. The diagnostic records a targeted configuration-budget revision and preserves the original Phase 2 run and 2025 holdout.

A further [hidden-layer depth sweep](mlp_depth_diagnostic.md) compared three through six hidden layers at fixed width 32, using chronological internal duration selection. Development scores were 0.6382, 0.6395, 0.6398, and 0.6400 respectively. Extra depth slightly improved training fit but did not improve the two-year development average. The original baseline remains in place.

The subsequent two-layer model scored 0.6335 on training and 0.6603 on development, worse than the original three-layer model's 0.6221/0.6382. It uses the same width, optimizer, folds, seeds, and duration-selection rule; the depth experiment document records the additional configuration and reproducible command.

A subsequent [width/regularization grid](mlp_regularization_diagnostic.md) tested widths 8/16/32 and weight decay 0.01/0.1/1.0. Width 32 with decay 0.1 scored 0.6376 on development, a tiny 0.09% reduction from the original 0.6382. Width 16 with decay 1.0 scored 0.6388 with 68% fewer parameters. These exploratory candidates do not replace the preserved original benchmark or establish final-test gains; 2025 remains held out.

A [shuffled 90/10 comparison](mlp_random_split_diagnostic.md) pooled all 1,207 pre-2025 transfer pairs and repeated three position-stratified splits with three model seeds each. The width-32, decay-0.1 MLP scored 0.6774 on random development versus its temporal reference's 0.6571 after expressing both on common 2024 evaluation scales. Split scores ranged from 0.5958 to 0.7493. The published temporal score of 0.6376 uses fold-specific scales; the diagnostic explains the rescaling and why mixed-year, overlapping-athlete splits do not replace forward validation.

The same diagnostic's 80/20 follow-up compares decay 0.1 and 1.0. Mean development scores are 0.6661 and 0.6649, with split standard deviations 0.0328 and 0.0291, versus 0.0631 for the earlier 90/10, decay-0.1 run. Most observed stability improvement accompanies the larger development partition; stronger decay adds a small improvement across these three splits but does not reduce variability between model seeds.
