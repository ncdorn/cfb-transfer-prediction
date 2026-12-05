# R3/R4 rerun on rates-v2 (labels-v3)

**Finalization update (December 2, 2026):** the subsequent [Stage 3 augmentation experiment](regular_season_rate_augmentation.md) completed and verified with no augmentation adopted. Its development `run.json` is the latest compute-ledger tip (1.373219 cumulative hours); the shuffled diagnostic described below is its predecessor. Historical results and scripts remain unchanged, and 2025 remains sealed.

Run November 11, 2026. The R3 development comparisons and R4 robustness checks were rerun unchanged on [rates-v2](regular_season_rate_dataset.md), which joins the same `retrospective-v1` folds to labels-v3. The runners, grids, seeds, selection, bootstrap and purge rules are the v1 rules; only the dataset and output paths differ. 2025 was not evaluated.

This is not a pre-registered test. labels-v3 was built after the v1 R3/R4 results were seen, and two participation gates were waived to build rates-v2. Read it as a label-coverage sensitivity check of the v1 conclusions. The v1 results remain the frozen reference.

## Reproduce

```sh
.venv/bin/python scripts/run_rates.py pilot --config config/regular_season_rates_dev_v2.json --output-dir outputs/regular_season_rates/rates_v2/pilot
.venv/bin/python scripts/run_rates.py development --config config/regular_season_rates_dev_v2.json \
  --pilot outputs/regular_season_rates/rates_v2/pilot/pilot.json --output-dir outputs/regular_season_rates/rates_v2/development
.venv/bin/python scripts/run_rates.py verify --config config/regular_season_rates_dev_v2.json --output-dir outputs/regular_season_rates/rates_v2/development
.venv/bin/python scripts/run_rates_r4.py run --config config/regular_season_rates_r4_v2.json --output-dir outputs/regular_season_rates/rates_v2/r4
.venv/bin/python scripts/run_rates_r4.py verify --config config/regular_season_rates_r4_v2.json --output-dir outputs/regular_season_rates/rates_v2/r4
```

- **Worktree.** These runs were made from `.claude/worktrees/athlete-stats-scraping-d36a97`, and R3 records script hashes by absolute path. So `run_rates.py verify` and `run_rates_r4.py` must be run from that worktree, which must stay at that path (it symlinks `data`, `outputs` and `.venv` to the main checkout). From the main checkout they fail the R3 script check. The [portal rerun](regular_season_rate_portal.md#rerun-on-rates-v2-november-11-2026) chains from this ledger (1.166 h), the [GRU fine-tuning search](regular_season_rate_gru_tuning.md) chains from it (1.202 h), and the [tuned shuffled-split diagnostic](rate_gru_random_split_diagnostic.md#follow-up-rates-v2-with-the-tuned-gru-settings) chains from that and is the current tip (1.318 h).
- **Configs.** [`config/regular_season_rates_dev_v2.json`](../config/regular_season_rates_dev_v2.json) and [`config/regular_season_rates_r4_v2.json`](../config/regular_season_rates_r4_v2.json) differ from the v1 configs only in contract version, dataset, prior run and output paths. The R4 config also has a new `declared` note.
- **Outputs.** All outputs (ignored) are in `outputs/regular_season_rates/rates_v2/`. `development/summary.md` and `r4/summary.md` have the full tables.
- **Verification.** R3 verify reloaded 350 fits and 72 pretraining checkpoints and reproduced them exactly. R4 verify reproduced its 48 purged fits and the full report.

**Compute.** `run_rates.py` reads both development and pilot hours from `prior_run`, but the latest ledger run (GP weighting, from commit `4d711c1`, merged into main after this run) records no pilot hours. So `outputs/regular_season_rates/rates_v2/prior_ledger.json` takes development hours from that run (0.663) and pilot hours from `pilot_r3` (0.0024). It records both sources' SHA-256.
- The pilot estimated 1.17 CPU hours with a 2× margin.
- R3 used 0.127 hours and R4 used 0.045.
- Cumulative development use after R4 was **0.835 of 12 hours**. This run's `outputs/regular_season_rates/rates_v2/r4/run.json` became the ledger tip; the [usage](regular_season_rate_usage.md) run chains from it. Like the other post-R3 runs, it records no pilot hours.

The ledger file's note lists the chain as R3 → R4 → random split → GP weighting. It omits `outputs/phase3/random_split_80_20_diagnostic/run.json` (0.005 h), which sits between R4 and the rate random split. The hours are unaffected because each run records cumulative use. The note was left as written because both runs pin the file's hash.

## Data change

Rate pairs (held-out / transfer train): 2023 went from 262 / 259 to 275 / 271, and 2024 from 334 / 521 to 348 / 546. Scales, held-out cohorts and selection all change, so the v1 and v2 S values are on slightly different rows. They are comparable in direction, not exactly.

## R3 selection

| Variant | S v1 | S v2 | Rank v1 → v2 |
| --- | ---: | ---: | --- |
| boosted_tree_h3_player | 0.6979 | 0.6989 | 2 → **1** |
| ridge_h3_destination | 0.7051 | 0.7025 | 4 → 2 |
| ridge_h3_player | 0.7066 | 0.7053 | 6 → 3 |
| ridge_h1_destination | 0.7148 | 0.7070 | 11 → 4 |
| gru_pretrained_h3_player | 0.7064 | 0.7106 | 5 → 5 |
| gru_pretrained_h3_destination | 0.6989 | 0.7133 | 3 → 7 |
| boosted_tree_h3_destination | 0.6921 | 0.7190 | **1** → 12 |
| gru_h3_player | 0.7410 | 0.7194 | 17 → 13 |
| persistence | 0.8487 | 0.8414 | 19 → 19 |

- **Champion.** The development champion changes from `boosted_tree_h3_destination` to `boosted_tree_h3_player`. A later [GRU fine-tuning search](regular_season_rate_gru_tuning.md) moves the declared champion to a tuned `gru_pretrained_h3_player` (0.6978), a near-tie.
- **Top of the table.** The top 12 variants are within 0.03 S of each other in both runs, so the ranking among them is not stable to this label change.
- **Unchanged findings.**
  - Every rate-output model beats persistence by about 0.10–0.16.
  - Direct rate outputs beat the matched totals controls by about 0.12–0.16.

## R4 paired comparisons

A difference is marked significant (*) when both the athlete- and destination-grouped 95% intervals exclude zero.

| Comparison | v1 | v2 |
| --- | ---: | ---: |
| gru_pretrained_h3_player − gru_h3_player | −0.0346 * | −0.0088 |
| gru_pretrained_h3_destination − gru_h3_destination | −0.0186 * | −0.0097 |
| mlp_pretrained_h3_player − mlp_h3_player | −0.0309 * | −0.0313 * |
| mlp_pretrained_h3_destination − mlp_h3_destination | −0.0197 | −0.0235 * |
| gru_h3_player − mlp_h3_player | −0.0029 | −0.0255 * |
| gru_h3_destination − mlp_h3_destination | −0.0129 | −0.0164 * |
| gru_h3_destination − gru_h3_player | −0.0236 * | +0.0036 |
| boosted_tree_h3_destination − boosted_tree_h3_player | −0.0059 | +0.0201 * |
| boosted_tree_h3_destination − boosted_tree_h1_destination | −0.0215 * | +0.0017 |

- **Pretraining.** It still lowers every MLP and GRU variant's S, but the GRU gains shrink and are no longer significant. The MLP gains are now significant in both contexts.
- **GRU vs MLP.** Scratch GRU now beats scratch MLP significantly in both contexts.
- **Destination context.** It no longer helps. It significantly hurts `boosted_tree_h3` (+0.0201, almost all in 2023), and `mlp_h1` is slightly worse (+0.0137; only the destination interval excludes zero). The other pairs are not significant.
- **Athlete purge.** No purged-minus-unpurged gap is larger than 0.01. Only `gru_h3_destination` excludes zero (+0.0081; v1 +0.0222). `gru_pretrained_h3_destination` no longer does (+0.0028; v1 +0.0259).
- **Original forecasts.** Against the original champion (`gru_scratch_h3_player`), the new champion is −0.0675 S [−0.1040, −0.0336] on rates and +0.0016 [−0.0177, +0.0217] on normalized totals. In v1 these were −0.0586 and +0.0114. Every new rate model still beats its original counterpart on rates. On totals, no new model is significantly worse on athlete intervals. Persistence and most tabular baselines are better; the neural models tie.

## Takeaway

These findings hold in both runs:
- direct rate outputs beat the matched totals controls;
- every rate-output model beats persistence (the totals controls do not).

One finding got stronger: the new rate models beat the original forecasts on rates. All 21 pairs are now significant; in v1, three were not.

These findings are fragile or changed:
- which model is best;
- whether destination context helps;
- how much pretraining or the GRU architecture matters.

Same-school pretraining for the MLP is significant in v2, but its player-context gain comes entirely from 2023: in 2024 pretraining hurts in both runs.

These comparisons depend on a few hundred held-out rows per year. Any model choice that rests on them should be treated as unsettled.
