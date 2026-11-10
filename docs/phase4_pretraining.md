# Phase 4 same-school pretraining

Phase 4 tests same-school pretraining followed by transfer fine-tuning for both three-season player encoders. It preserves the [Phase 1 dataset](phase1_dataset.md), [Phase 2 MLP](phase2_baselines.md), and [Phase 3 GRU](phase3_sequence.md) contracts. The benchmark remains retrospective; historical position timing and destination knowledge are unverified. No 2025 forecast is evaluated.

## Reproduce

Use the populated Phase 1 dataset and preserved Phase 2/3 development artifacts:

```sh
LOKY_MAX_CPU_COUNT=1 .venv/bin/python -m unittest discover -s tests -p test_phase4.py -v
LOKY_MAX_CPU_COUNT=1 .venv/bin/python scripts/run_phase4.py pilot \
  --prior-run outputs/phase3/development/run.json \
  --output-dir outputs/phase4/pilot
LOKY_MAX_CPU_COUNT=1 .venv/bin/python scripts/run_phase4.py development \
  --prior-run outputs/phase3/development/run.json \
  --output-dir outputs/phase4/development
.venv/bin/python scripts/summarize_phase4.py
```

Use new output directories for repeats; pass the matching pilot with `--pilot`. `--prior-run` must point to the latest run accounting for cumulative development compute, and `--prior-pilot` carries cumulative pilot compute. Defaults reference the Phase 3 pilot and Phase 2/3 scratch runs; override `--baseline-dir`, `--sequence-dir`, and `--dataset-dir` when reproducing elsewhere. These commands are offline and require no API key or new dependency.

The November 9 verification used the existing lockfile in a temporary local environment because cloud placeholders in the project environment blocked Python imports. Package versions were unchanged. The environment can be reproduced without replacing the project environment:

```sh
UV_CACHE_DIR=/private/tmp/cfb-phase4-uv-cache \
UV_PROJECT_ENVIRONMENT=/private/tmp/cfb-phase4-venv \
uv sync --locked --python .venv/bin/python --link-mode copy
```

For this environment, replace `.venv/bin/python` above with `/private/tmp/cfb-phase4-venv/bin/python` and set `PYTHONPYCACHEPREFIX=/private/tmp/cfb-phase4-pycache` to avoid cloud-backed bytecode caches. Installing locked packages may download dependencies; dataset construction and training remain offline.

## Temporal training protocol

Each outer fold has separate internal and outer pretraining checkpoints for every architecture, configuration, and seed. Pretraining is player-only and uses complete audited same-school target pairs; missing histories remain eligible. Unknown outcomes are never fabricated as zeros.

| Transfer evaluation season | Checkpoint used for internal fine-tuning selection | Checkpoint used for outer transfer refit |
| --- | --- | --- |
| 2023 | Same-school outcomes through 2021 | Same-school outcomes through 2022 |
| 2024 | Same-school outcomes through 2022 | Same-school outcomes through 2023 |

Within each permitted same-school corpus, reserve its last outcome season to select pretraining duration. Fit selector history/target transformations and position-specific yards evaluation scales on earlier same-school rows only. Select an epoch with position-balanced normalized yards MAE, then refit from scratch for that duration on the full permitted same-school corpus. The pretraining objective is the existing equally weighted observed-count/yard masked Huber loss, with delta 1 in scaled units.

For each internal/outer transfer stage, history and target transformations are fitted on its permitted same-school training corpus; destination transformations use only that stage's transfer-training rows. These exactly match the preserved scratch preprocessing, which is verified before training. Duration-selector transformations are discarded before the full-corpus refit. The internal stage never sees outcomes or fitted transformations from its transfer-validation season. Evaluation scales always come from the frozen corresponding transfer-training cohort, independently of neural target scaling.

Only player-encoder weights, the GRU position encoder, and the learned missing-history vector are transferred. Destination encoders, fusion layers, position-specific transfer heads, and AdamW optimizer state start afresh. Fine-tuning updates every branch. Internal fine-tuning uses the last transfer-training season to select its own duration, then the outer transfer model refits for that duration with the outer pretraining checkpoint.

## Controlled comparisons and compute

[`config/phase4.json`](../config/phase4.json) preserves the three ordered MLP and GRU configurations, seeds 0/1/2, patience 20, batch size 64, and 200-epoch fine-tuning ceiling from the scratch experiments. Pretraining has a 100-epoch ceiling. MLP widths are 32/64/64; GRU widths are 24/48/48. Learning rates are 0.001/0.001/0.0003, with weight decay 0.01. Both player-only and destination-aware fine-tuning are included. Networks remain under 100,000 parameters.

Pretraining checkpoints are shared between the two context variants within the same architecture/configuration/seed/boundary. They are never shared across temporal boundaries. The complete run adds 72 pretraining duration-selection fits, 72 pretraining refits, 72 fine-tuning duration-selection fits, and 72 transfer refits. The scratch results are verified and reused. Pretraining and fine-tuning steps and time are reported separately; all new development work consumes the remaining shared 12-hour allowance. The pilot measures both architectures and stages with chronological validation overhead and a two-times planning margin against the separate cumulative 0.5-hour pilot allowance.

Configuration selection averages seed scores and weights the two development seasons equally, with configuration order breaking exact ties. Paired differences compare pretraining against scratch within each architecture, GRU against MLP after pretraining, and the destination ablation. The report also compares every fixed configuration against its scratch counterpart. The 1,000 paired athlete bootstrap draws retain equal position/year weighting and fixed evaluation scales; intervals condition on selected configurations and omit selection uncertainty. Negative pretrained-minus-scratch differences favor pretraining. Negative transfer is reported without automatically enlarging the model or corpus.

## Development results

Completed November 9, 2026 on both development folds and all three seeds. Scores average seed errors and weight positions and years equally; lower is better.

| Model | 2023 | 2024 | Equal-year mean |
| --- | ---: | ---: | ---: |
| Scratch player-only MLP | 0.6654 | 0.6417 | 0.6536 |
| Pretrained player-only MLP | 0.6583 | 0.6462 | 0.6523 |
| Scratch destination-aware MLP | 0.6355 | 0.6590 | 0.6472 |
| Pretrained destination-aware MLP | 0.6454 | 0.6612 | 0.6533 |
| Scratch player-only GRU | 0.6368 | 0.6397 | 0.6382 |
| Pretrained player-only GRU | 0.6400 | 0.6476 | 0.6438 |
| Scratch destination-aware GRU | 0.6300 | 0.6488 | 0.6394 |
| Pretrained destination-aware GRU | 0.6362 | 0.6526 | 0.6444 |

| Pretrained minus scratch | Difference | Athlete bootstrap 95% interval |
| --- | ---: | --- |
| Player-only MLP | -0.0013 | [-0.0096, +0.0070] |
| Destination-aware MLP | +0.0061 | [+0.0001, +0.0120] |
| Player-only GRU | +0.0056 | [+0.0002, +0.0107] |
| Destination-aware GRU | +0.0050 | [-0.0012, +0.0112] |

In the original frozen comparison, same-school pretraining does **not** improve the best development result. Its small player-only MLP gain has an interval including zero; the other three point estimates worsen. The destination-aware MLP and player-only GRU show negative transfer under this development protocol, with intervals narrowly above zero. These are conditional development comparisons, not final-test claims. The original benchmark's best baseline is the one-season destination-aware MLP at 0.638170, compared with the scratch player-only GRU's 0.638237. An earlier exploratory one-season MLP regularization diagnostic reached 0.637602; it was outside that frozen comparison.

After pretraining, GRU-minus-MLP differences are -0.0084 for player-only models (interval [-0.0162, -0.0001]) and -0.0089 with destination context ([-0.0187, +0.0005]). Destination context does not improve the pretrained models' selected averages. Full fixed-configuration comparisons and position/target/history-depth errors are saved; the same-school corpus and model sizes were not expanded in response to these results.

Selected pretrained settings are MLP width 32 at learning rate 0.001 without context, MLP width 64 at 0.0003 with context, GRU width 48 at 0.0003 without context, and GRU width 24 at 0.001 with context. Seed-score standard deviations for 2023/2024 are 0.0123/0.0047, 0.0168/0.0053, 0.0028/0.0060, and 0.0084/0.0018 respectively. Pretraining durations range from 4–57 epochs; fine-tuning durations range from 9–123.

| Transfer validation | Pretraining corpus | Rows / athletes | Overlapping validation athletes / earlier rows |
| --- | --- | --- | --- |
| Internal 2022 | Through 2021 | 13,433 / 7,016 | 199 / 386 |
| Outer 2023 / internal 2023 | Through 2022 | 14,969 / 7,593 | 261 / 519 |
| Outer 2024 | Through 2023 | 16,461 / 8,265 | 321 / 619 |

The pilot estimated a 1.887-hour development ceiling with a two-times margin. The actual run took **563.42 seconds / 0.1565 CPU hours**, bringing recorded cumulative development consumption to **0.1853 hours** of the shared 12-hour limit. Cumulative pilot consumption is 0.000758 hours of its separate 0.5-hour allowance. The Phase 4 configuration SHA-256 is `ec3c96c443b9ef8017ba0d3f56e8713de25b5180ffb5cc2504902c1a2691b1db`; the frozen flat-data SHA-256 remains `95860328e64e64c3e078f7178f875648c02031e94e832dc5171b36c1d96c5264`.

| Training stage, including duration selection and refits | Optimizer steps | Training seconds |
| --- | ---: | ---: |
| Same-school pretraining | 1,115,508 | 501.12 |
| Transfer fine-tuning | 45,328 | 26.31 |

The remaining elapsed time covers preprocessing, artifact writing, and comparisons. Pretraining adds substantial optimization without a reliable forecast gain in this experiment.

## Artifacts and verification

Generated artifacts under ignored `outputs/phase4/` include:

- `pilot/pilot.json`: measured throughput, optimizer-step ceiling, provenance, and cumulative compute gate.
- `development/run.json`: all fits, settings, selections, curves, metrics, comparisons, and checkpoint lineage.
- `development/pretraining/*.json` and `*.pt`: exact corpus/selector IDs, outcome years, overlap counts, fitted transformations, durations, hashes, and fold-specific player-only checkpoints.
- `development/checkpoints/*.pt` and `predictions.jsonl`: transfer models and predictions on the exact frozen held-out rows in order.
- `development/summary.md` and `diagnostics.json`: scores and position/history-depth slices.
- `development/verification.json`: checkpoint reproduction, pretraining/fine-tuning compute, and pretrained-minus-scratch count/yard MAE and RMSE by position/year.

The summarizer verifies every pretraining corpus against the frozen partitions, nested temporal boundaries, preprocessing and manifest hashes, and every transfer checkpoint against saved predictions and metrics exactly. Unit tests exercise selective weight transfer, fresh transfer branches, end-to-end gradients, temporal leakage guards, compute exhaustion, pilot invalidation, and corrupted artifacts. Raw data, generated datasets, outputs, and checkpoints remain outside Git.

All **42 repository tests pass**. All **72 pretraining checkpoints** pass corpus/lineage checks, and all **72 transfer checkpoints** reproduce saved predictions and metrics exactly. Full corpus IDs are repeated across checkpoint manifests for auditability; a later storage cleanup could consolidate identical partition manifests and retain their hashes in each checkpoint record.

Athlete overlap is expected in the primary chronological benchmark and is reported for each internal/outer pretraining corpus. It is not evidence of unseen-player performance. Athlete-purged and complete-input sensitivities, final selection freezing, and the once-only 2025 evaluation remain Phases 5–6.

## Sequential follow-ups

After this original experiment, [slower-encoder fine-tuning and stronger transfer regularization](phase4_finetuning_diagnostic.md) were run sequentially with matched scratch controls and preserved pretraining checkpoints. The new best development candidate is a scratch player-only GRU at **0.625576**; the best pretrained GRU scores **0.630501**. Both optimizer changes were declared before their runs and expand only the targeted transfer configuration budget. A [zero-production label analysis](phase4_label_diagnostic.md) confirms the coverage mismatch but finds most GRU excess error on other labeled outcomes. All 45 tests pass; all 288 new follow-up checkpoints reproduce predictions. These are exploratory development results pending Phase 5 robustness checks; 2025 remains unevaluated.
