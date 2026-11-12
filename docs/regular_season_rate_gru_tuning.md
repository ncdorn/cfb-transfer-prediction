# GRU fine-tuning search (pre-R5)

**Status: frozen November 11, 2026, before the first fit (config sha256 `1f04209887bc…`), and run the same day; both pretrained GRUs adopt a tuned configuration, and the declared champion becomes `gru_pretrained_h3_player`, a near-tie with the boosted tree.** See [results](#results-november-11-2026). One round of fine-tuning hyperparameter search for the four rate-output GRU matrix variants on [rates-v2](regular_season_rate_v2_rerun.md). The rules are in [`config/regular_season_rates_gru_tuning.json`](../config/regular_season_rates_gru_tuning.json). 2025 is not evaluated.

This is exploratory tuning on the development folds, drafted after the rates-v2 R3/R4, [usage](regular_season_rate_usage.md) and [portal](regular_season_rate_portal.md) results were seen. It is not a pre-registered test. The user chose the dataset (rates-v2), the grid and a GRU-only expansion on November 11.

## Why

R3 searched three GRU configurations (width 24/48, learning rate 1e-3/3e-4, weight decay 0.01). On the original totals benchmark, two [Phase 4 optimizer follow-ups](phase4_finetuning_diagnostic.md) helped the GRU: an encoder learning-rate multiplier of 0.1 (−0.012, interval excluding zero) and weight decay 0.1 (small). Neither was tried on rates. In rates-v2 R3, the GRUs trail the boosted-tree champion (`boosted_tree_h3_player`, 0.6989) by 0.012 to 0.024 S, and some 2023 scratch GRU fits still select a one-epoch duration.

## Grid

Twelve candidates per variant. Each later candidate changes one base R3 configuration (same width and base learning rate).

| Index | Name | Change from its base |
| --- | --- | --- |
| 0–2 | `r3_c0`–`r3_c2` | none (the R3 grid, refit) |
| 3–5 | `encoder_lr` | player encoder, GRU position encoder and missing-history parameters at learning rate × 0.1 |
| 6–8 | `encoder_lr_decay` | the same multiplier, with weight decay 0.1 |
| 9–11 | `dropout` | dropout 0.1 on the player representation and the fusion output |

- **Variants:** `gru_h3_player`, `gru_h3_destination`, `gru_pretrained_h3_player`, `gru_pretrained_h3_destination`. The multiplier applies to scratch and pretrained alike, as in Phase 4.
- **Pretraining is not retrained.** Every candidate reuses the rates-v2 R3 GRU encoder of its base index (same boundary, stage and seed), hash-checked against the R3 run. Only fine-tuning changes.
- **Dropout** adds no parameters, so state keys and parameter counts match the base network. It is inactive at prediction.
- **Unchanged:** data, folds, masks, transforms, loss and target weights, batch size, 200-epoch ceiling, patience 20, duration selection, refit rule and seeds.
- **Cap revision:** the per-variant configuration cap rises from three ([`config/phase1.json`](../config/phase1.json)) to twelve for these four variants only. Ridge, boosted trees and MLPs keep three.

## Decision rule

- **Selection:** per variant, the lowest S among all twelve candidates; ties keep candidate order (`run_rates.select`).
- **Adoption:** the tuned selection replaces the R3 configuration only if all hold:
  - its index is 3 or above;
  - its S is lower than the R3 selection's;
  - both athlete- and destination-grouped 95% intervals of (tuned − R3) lie below zero;
  - the difference is negative in both 2023 and 2024.
- **Champion:** the R4 champion stays unless an adopted GRU has the lowest S among the R4 suite (totals controls excluded). Exact ties keep the R4 champion.
- **Caveat:** the tuned selection is chosen on the same held-out rows it is compared on, from twelve candidates against R3's three, so its S and intervals are optimistic. Intervals exclude seed, selection and tuning uncertainty. Any later GRU-versus-tree comparison must report the candidate counts.

## Implementation and checks

[`scripts/run_rates_gru_tuning.py`](../scripts/run_rates_gru_tuning.py) imports the R3 modules unchanged. Its `train` copies `rate_models.train` for rate outputs and builds a `DropoutNetwork` only when a candidate declares dropout.

- **Tests** ([`tests/test_rate_gru_tuning.py`](../tests/test_rate_gru_tuning.py)):
  - without dropout, training reproduces `rate_models.train` bitwise, with and without the multiplier;
  - the dropout network has the base state keys and parameter count, and equals the base network in eval mode;
  - dropout training is seed-deterministic;
  - the candidate validator rejects grids that reorder the R3 grid, change width or base learning rate, add unknown keys, duplicates or explicit default values (dropout 0, multiplier 1), or exceed the cap.
- **Run:** every R3-index refit must equal the R3 predictions exactly, or the run fails.
- **Verify:** reloads every checkpoint, checks settings, kind, duration and variant, re-compares R3-index refits with R3, reproduces predictions, scores and the report, and checks each pretrained fine-tune links to its base R3 encoder.

## Reproduce

Run from the `athlete-stats-scraping-d36a97` worktree, because the rates-v2 R3 run pins script hashes by that path. The worktree is now on branch `gru-tuning`; its R3 scripts are byte-identical to `d0f6db0`.

```sh
cd .claude/worktrees/athlete-stats-scraping-d36a97
.venv/bin/python scripts/run_rates_gru_tuning.py run
.venv/bin/python scripts/run_rates_gru_tuning.py verify
```

**Compute:** 0.036 CPU hours, against a 2× estimate of 0.405. `prior_run` is the rates-v2 portal rerun (1.166 h), and no run came between them. The cumulative ledger stands at **1.202 of 12 hours**; this run's `outputs/regular_season_rates/rates_v2/gru_tuning/run.json` became the ledger tip; the [tuned shuffled-split diagnostic](rate_gru_random_split_diagnostic.md#follow-up-rates-v2-with-the-tuned-gru-settings) chains from it.

**Checks:** all 72 R3-index refits (c0–c2) reproduced the rates-v2 R3 predictions exactly. Verify reloaded all 288 checkpoints, reproduced predictions, scores and the report, and linked every pretrained fine-tune to its base R3 encoder. All 165 repository tests pass.

## Results (November 11, 2026)

S on the frozen rates-v2 held-out cohort; lower is better. Intervals are tuned minus R3, from 1,000 paired cluster-bootstrap draws.

| Variant | R3 | Tuned | Difference | 2023 / 2024 | Athlete 95% | Destination 95% | Adopted |
| --- | --- | --- | ---: | --- | --- | --- | --- |
| gru_h3_player | c1 0.7194 | c1 0.7194 | 0 | – | – | – | no |
| gru_h3_destination | c1 0.7230 | c1 0.7230 | 0 | – | – | – | no |
| gru_pretrained_h3_player | c0 0.7106 | c8 **0.6978** | −0.0128 | −0.0166 / −0.0089 | [−0.0208, −0.0047] | [−0.0191, −0.0063] | **yes** |
| gru_pretrained_h3_destination | c1 0.7133 | c7 **0.7009** | −0.0124 | −0.0200 / −0.0047 | [−0.0203, −0.0044] | [−0.0202, −0.0044] | **yes** |

- **Adopted:**
  - `gru_pretrained_h3_player` adopts c8: width 48, learning rate 3e-4, encoder multiplier 0.1, weight decay 0.1.
  - `gru_pretrained_h3_destination` adopts c7: width 48, learning rate 1e-3, encoder multiplier 0.1, weight decay 0.1.
  - Both meet every condition of the rule. Excluding numerator disagreement gives −0.0117 and −0.0126.
- **The encoder learning-rate multiplier helps mainly pretrained models.**
  - **Pretrained, width 48:** S falls by 0.009–0.013. Adding weight decay 0.1 there changes it by only 0.0002–0.0005.
  - **Pretrained, width 24:** the gains are smaller, 0.003–0.008.
  - **Scratch, width 48:** at learning rate 1e-3 the multiplier raises S by 0.019–0.024; at 3e-4 it moves S by 0.0004 or less.
  - **Scratch, width 24:** the player-only GRU improves by 0.006. No scratch multiplier candidate beats its variant's R3 selection.
  - **Reading:** this fits the multiplier's purpose. A slower update keeps a pretrained encoder near its starting point, while a scratch encoder that learns slowly just trains less. On the totals benchmark, the multiplier helped the width-48 scratch GRU; on rates it does not.
- **Dropout does not help consistently.** Its candidates change S by −0.012 to +0.009, with 8 of 12 within ±0.003. The largest gain, −0.012 for scratch player-only at width 24, comes entirely from 2023 (2024: +0.002). No dropout candidate is a selection.
- **Scratch GRUs keep their R3 configurations.** One-epoch durations remain. In each scratch variant, the R3 selection has 1 of 6 fits at one epoch, and the c4 and c7 multiplier candidates have 3 of 6. No pretrained candidate selected one epoch.
- **Pretraining comparison.** At the same candidate index, pretrained minus scratch ranges from −0.005 to −0.046 (all 24 pairs negative). The large gaps at multiplier indices partly reflect the multiplier hurting scratch models, so the matched comparison of record remains R4's.

**Champion.** Under the declared rule, the champion changes from `boosted_tree_h3_player` (0.6989) to **`gru_pretrained_h3_player` (0.6978)**. Read this as a tie, not a GRU win:
- the margin is 0.0011 S, and no paired GRU-minus-tree interval was declared or computed (the intervals above are tuned minus R3, with half-widths of 0.006–0.008);
- the years split: the GRU loses 2023 (0.7179 versus 0.7042, +0.0137) and wins 2024 (0.6776 versus 0.6936, −0.0160);
- the GRU's S is the best of 12 candidates chosen on these rows, while the tree's is the best of 3.

What this run does show is that the best pretrained GRU now matches the boosted tree on development S. Before, it trailed by 0.012.

**For R5.** The final-test contract must name its primary model before any 2025 scoring. By default the primary is this rule's champion, the tuned `gru_pretrained_h3_player`, with `boosted_tree_h3_player` as a pre-declared secondary. Any other choice must be stated, with its reason, before scoring. The candidate counts are: ridge, boosted tree and MLP 3 each; GRU 3 in R3 and 12 here.

Full tables are in `outputs/regular_season_rates/rates_v2/gru_tuning/summary.md` and `report.json` (git-ignored).
