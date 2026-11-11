# GRU athlete-grouped shuffled split

Run November 10, 2026 on the frozen retrospective-v1 CFBD regular-season **totals** dataset, with no API requests. The two selected [Phase 3](phase3_sequence.md) GRUs were retrained on shuffled 80/20 splits of the pooled 2021–2024 transfer pairs, **holding out whole athletes**. The player-only GRU scored **0.6474** on the development sets, compared with **0.6570** for its temporal results on the same evaluation scales. The destination-aware GRU scored 0.6576, compared with 0.6574. Lower is better. These are descriptive comparisons on different evaluation rows, not paired estimates. **2025 remains unevaluated**, and no configuration is promoted.

## Why group by athlete

The GRU reads three calendar seasons of history. In a shuffled split of individual season pairs, a development pair's outcome season can reappear as a history token in a later training pair for the same athlete. That would train on held-out labels and violate the prediction-cutoff rule. The [MLP shuffled splits](mlp_random_split_diagnostic.md) did not group athletes: its 80/20 splits shared 30/36/39 athletes across training and development. Here, every athlete is entirely in training or entirely in development, at both the outer and internal levels. All recorded athlete overlaps are zero.

Grouping removes direct athlete-level leakage, but not every path:

- Seasons are mixed: a 2022 development athlete is predicted by a model trained partly on 2023–2024 outcomes of other athletes.
- Destination features are the destination team's prior-season totals ([Phase 1](phase1_dataset.md)). A development athlete's season-Y yards at team T are part of T's season-Y totals, which become destination features for training pairs entering T in season Y+1. This affects only the destination-aware GRU and is aggregated.
- The fixed normalization corpus contains same-school histories through 2023, which can include a 2021–2022 development athlete's outcome season, but only inside aggregate moments.

The experiment therefore measures retrospective generalization to **unseen athletes**, not prospective forecasting. The temporal benchmark remains the forecasting evaluation.

## Protocol

[`config/gru_random_split_80_20_diagnostic.json`](../config/gru_random_split_80_20_diagnostic.json) uses the same 1,207-pair transfer pool as the MLP diagnostic (deduplicated 2023/2024 fold `transfer_train` and `heldout` IDs; same-school pairs are not added). `StratifiedGroupKFold` with five folds, stratified by position and grouped by `player_id`, takes its first fold as the development set for split seeds 0/1/2:

| Split | Training | Development | Dev QB/RB/WR/TE | Dev 2021/2022/2023/2024 |
| --- | ---: | ---: | --- | --- |
| 0 | 965 | 242 | 56/48/104/34 | 30/52/64/96 |
| 1 | 966 | 241 | 55/48/103/35 | 32/42/66/101 |
| 2 | 966 | 241 | 55/48/103/35 | 23/58/60/100 |

Treatments are exactly the selected Phase 3 settings, validated against the Phase 3 report: the player-only GRU with width 48 (11,240 parameters) and the destination-aware GRU with width 24 (4,208 parameters). Both use learning rate 0.001, weight decay 0.01, and three-season histories. Each split trains model seeds 0/1/2. Results average individual-model scores over model seeds and then split seeds; they are not ensemble predictions.

For duration selection, a ten-fold athlete-grouped split inside each outer training partition (seed: outer seed plus 10,000) gives about 868 internal training and 97 internal validation pairs. Select the earliest minimum internal score with patience 20 and a 200-epoch ceiling, then refit from the same model seed on all outer training pairs for that duration. Outer development labels never choose epochs.

As in the MLP diagnostic, player-feature and target normalization use the fixed 16,461 same-school examples from the original 2024 fold's pretraining partition (outcomes through 2023). Destination normalization uses only the respective transfer training partition. All scores use the original 2024 fold's position yards scales. Phase 3 temporal scores are recomputed from saved per-position errors on those scales; the published 0.6382/0.6394 use each fold's own scales and are not directly comparable.

## Results

Position-balanced normalized yards MAE on common 2024 scales:

| Model | Temporal training | Temporal dev | Grouped training | Grouped dev | Dev split SD |
| --- | ---: | ---: | ---: | ---: | ---: |
| Player-only GRU, width 48 | 0.6217 | 0.6570 | 0.6147 | **0.6474** | 0.0102 |
| Destination-aware GRU, width 24 | 0.6105 | 0.6574 | 0.6094 | 0.6576 | 0.0072 |
| Persistence | – | 0.7362 | 0.7329 | 0.7541 | 0.0053 |

| Split seed | Player-only GRU dev | Destination-aware GRU dev | Persistence dev |
| --- | ---: | ---: | ---: |
| 0 | 0.6603 | 0.6677 | 0.7592 |
| 1 | 0.6353 | 0.6511 | 0.7467 |
| 2 | 0.6466 | 0.6541 | 0.7563 |
| Mean | 0.6474 | 0.6576 | 0.7541 |

The player-only GRU's grouped mean is about **1.5% lower error** than its temporal reference; the destination-aware GRU is unchanged. Persistence is harder on these development sets (0.7541 versus 0.7362 temporally), so the relative margin over persistence widens more: 14.1% versus 10.8% for the player-only GRU, and 12.8% versus 10.7% for the destination-aware GRU. Different rows, year mixtures, training sizes, and duration-selection partitions prevent attributing these differences to the extra training data alone. The temporal persistence score is not stored in this run's report: it is the mean of the 2023 and 2024 `persistence` fits in `outputs/phase2/development/run.json` (0.7237 and 0.7487), each rescored as the position-balanced yards MAE divided by the 2024 fold's `evaluation_yards_scales_ddof0`.

Split variability (SD of the three seed-averaged split scores) is 0.0102 and 0.0072, smaller than the MLP's ungrouped 80/20 split SD of 0.0291–0.0328. The mean within-split model-seed SD is 0.0060 for both GRUs. Split 0 chose much longer durations (38–110 epochs versus 9–48 elsewhere), fitting training more closely (0.588 player-only, 0.589 destination-aware) and scoring worst on development.

The player-only GRU's development yards MAEs, averaged over split/model seeds, are QB 740.90, RB 252.23, WR 198.83, and TE 95.43. The temporal benchmark remains the main forecasting evaluation, and Phase 5 selection is unchanged.

## Reproduce and inspect

From the repository root, with the Phase 1 dataset and Phase 3 development run present:

```sh
LOKY_MAX_CPU_COUNT=1 .venv/bin/python scripts/diagnose_gru_random_split.py \
  --prior-run outputs/regular_season_rates/r4/run.json
LOKY_MAX_CPU_COUNT=1 .venv/bin/python -m unittest discover -s tests -p 'test_gru_random_split.py' -v
```

`--prior-run` carries cumulative compute; it was the latest completed run, the R4 rate robustness report (0.4836 hours). `--reference-run` defaults to `outputs/phase3/development/run.json`, and the runner rejects treatments that differ from its selected settings. Use a new `--output-dir` for repeats; existing directories are rejected. The run took **18.1 seconds**, bringing cumulative development consumption to **0.4886 CPU hours** of 12. Later runs should pass this report as `--prior-run`.

After the run, the runner's protocol text was corrected to name the destination-feature path above, and it now also records `helper_script_sha256` for the imported `diagnose_mlp_random_split.py` helpers. Training code is unchanged; the recorded run's `diagnostic_script_sha256` identifies the earlier revision, and the helper file is unchanged from the committed version.

Ignored artifacts under `outputs/phase3/random_split_80_20_diagnostic/` contain `run.json` (exact outer/internal partition IDs, year/position counts, athlete overlaps, pilot, learning curves, durations, per-position errors, preprocessing, temporal references, hashes), `predictions.jsonl`, and the 18 checkpoints. The three new tests cover grouping, determinism, fraction validation, rejection of non-selected settings, and an end-to-end synthetic run that reloads every checkpoint and reproduces saved predictions.
