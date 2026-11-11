# R2 fold and position support check

Run November 10, 2026. This is the first R2 step of the [rate plan](regular_season_rate_plan.md): do the [R1 participation labels](regular_season_participation_labels.md) give every required fold, partition and position nondegenerate rate support? It is label-only: no model was trained and no prediction or error was read.

```sh
.venv/bin/python scripts/rate_support.py
.venv/bin/python -m unittest discover -s tests -p test_rate_support.py -v
```

`scripts/rate_support.py` joins the frozen `retrospective-v1` folds to `labels-v2` outcome labels and writes `outputs/regular_season_rates/support_v2.json` (ignored). It was first run on `labels-v1`; the v2 revision changes no transfer cell below and lowers pretraining cells by at most 10 pairs. It exits nonzero if any rule fails. A **rate pair** is an outcome with accepted regular-season GP > 0 and observed count/yards. Verified GP = 0 counts as a GP label but not a rate pair. The reserved 2025 held-out set is unlabeled until R5 and is not checked; the 2025 fold's other (final-refit) partitions are.

## Rules and result

The plan's hard rules apply to every partition the 2023, 2024 and 2025 folds use for training, nested selection, pretraining-duration selection or evaluation:

- every position has ≥2 rate pairs in each training partition and ≥1 in each evaluated partition;
- the population (ddof=0) scales of each transfer-training partition that scores an evaluated partition are positive and finite.

**Both variants pass:** all accepted labels, and labels excluding records flagged `numerator_disagreement` (the planned sensitivity analysis).

## Support (rate pairs / examples)

| Fold | Partition | QB | RB | WR | TE |
| --- | --- | ---: | ---: | ---: | ---: |
| 2023 | internal transfer train (2021) | 18/27 | 27/37 | 47/71 | **5/12** |
| 2023 | internal transfer validation (2022) | 43/67 | 31/52 | 72/114 | 16/26 |
| 2023 | transfer train | 61/94 | 58/89 | 119/185 | 21/38 |
| 2023 | **held-out** | 53/75 | 48/64 | 119/145 | 42/58 |
| 2024 | transfer train | 114/169 | 106/153 | 238/330 | 63/96 |
| 2024 | **held-out** | 66/108 | 66/88 | 144/186 | 58/77 |
| 2025 | transfer train (final refit) | 180/277 | 172/241 | 382/516 | 121/173 |

The 2024 internal partitions equal the 2023 transfer train/held-out sets, and the 2025 internal partitions equal the 2024 ones. Pretraining is ample: the smallest position cell is QB with 1,204 rate pairs in 2023 internal pretraining (1,040 in the nested duration-training split). Duration-validation cells have at least 148. Excluding flagged records changes no transfer cell's minimum and lowers pretraining minimums by about 5%.

## Evaluation scales (count/G, yards/G)

| Scale partition | QB | RB | WR | TE |
| --- | --- | --- | --- | --- |
| 2023 internal (2021, 5 TE) | 12.27, 90.5 | 5.45, 27.6 | 1.76, 24.8 | **2.09, 19.2** |
| 2023 transfer train | 13.50, 104.3 | 4.98, 27.4 | 1.76, 24.5 | 1.34, 13.2 |
| 2024 transfer train | 12.96, 98.2 | 5.12, 27.9 | 1.66, 23.2 | 1.23, 13.7 |
| 2025 transfer train | 12.97, 98.8 | 5.26, 27.7 | 1.63, 22.6 | 1.12, 12.9 |

## Decision: thin internal TE scale

The thinnest cell is the 2023 fold's internal TE scale: 5 rate pairs (of 12 examples; the original totals benchmark had the same 12). Its scales are about 1.5× every other TE estimate, so the 2023 **nested** selection score weights TE errors about a third less than other positions. Reported 2023/2024 dev scores use the stable fold scales and are unaffected.

Decided November 10, 2026, before any R3 training or error inspection: **keep it as specified.** Sufficiency is the hard minimum of ≥2 training rate pairs (`scale_min_training_rate_pairs` in the [planning config](../config/regular_season_rates.json)), and internal selection keeps its own 2021 transfer-training scales. There is no fallback scale or sensitivity rerun. The down-weighting is a known limitation of 2023 nested selection.
