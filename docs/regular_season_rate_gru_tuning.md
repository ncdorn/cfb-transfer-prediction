# GRU fine-tuning search (pre-R5)

**Status: frozen November 11, 2026, before the first fit (config sha256 `1f04209887bc…`); run pending.** One round of fine-tuning hyperparameter search for the four rate-output GRU matrix variants on [rates-v2](regular_season_rate_v2_rerun.md). The rules are in [`config/regular_season_rates_gru_tuning.json`](../config/regular_season_rates_gru_tuning.json). 2025 is not evaluated.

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

**Compute:** the 2× estimate is 0.405 CPU hours; the ledger stood at 1.166 h of 12 before this run (`prior_run`: the rates-v2 portal rerun).
