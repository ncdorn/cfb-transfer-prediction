# R3 regular-season rate development results

Run November 10, 2026. This is the R3 deliverable of the [rate plan](regular_season_rate_plan.md): the frozen [R2 contract](regular_season_rate_dataset.md) (`regular_season_rates_dev.json`, `regular-season-rates-v1`) run on the 2023 and 2024 forward-validation folds. It covers baselines, history/context ablations, the eight-condition MLP/GRU × scratch/pretrained × player/destination matrix and the totals-plus-GP control. The reserved 2025 test was not evaluated. Grouped paired intervals, robustness slices, athlete purges and the original-forecast comparison are in [R4](regular_season_rate_robustness.md).

## Reproduce

```sh
.venv/bin/python scripts/run_rates.py pilot --prior-pilot outputs/regular_season_rates/pilot/pilot.json --output-dir outputs/regular_season_rates/pilot_r3
.venv/bin/python scripts/run_rates.py development --pilot outputs/regular_season_rates/pilot_r3/pilot.json --output-dir outputs/regular_season_rates/development
.venv/bin/python scripts/run_rates.py verify --output-dir outputs/regular_season_rates/development
```

Outputs (ignored) go to `outputs/regular_season_rates/development/`: `run.json` (fits, curves, selection, differences, converter, coverage, compute), `predictions.jsonl`, `checkpoints/`, `pretraining/`, `summary.md` and `verification.json`. **Verify** refits every deterministic transform and converter, reloads all 348 fit checkpoints, recomputes the two persistence fits, and checks 72 pretraining checkpoint hashes. It reproduced every held-out prediction, row order, cohort mask, score, selection and difference exactly.

## Compute

Development used **0.126 CPU hours** on one thread, of which pretraining was 0.095. Cumulative development use is 0.444 of 12 hours. The pilot was rerun after the runner was written and chains its predecessor's pilot hours (cumulative 0.0024 of 0.5); its ceiling estimate was 0.99 hours. Two smoke runs took about one minute in total and are not in either total. They used a tiny scratch config (2 epochs, one configuration per family, 3 tree iterations), and their scores were never read. Pretraining took 241,585 MLP and 333,771 GRU optimizer steps (99 s and 228 s) over 72 encoder fits.

| Fold | Corpus | Same-school rows | GP-labeled (= rate pairs) | Outcome years | Held-out athletes also in corpus |
| --- | --- | ---: | ---: | --- | ---: |
| 2023 | inner | 13,433 | 8,651 | 2014–2021 | 193 |
| 2023 | outer | 14,969 | 9,800 | 2014–2022 | 261 |
| 2024 | inner | 14,969 | 9,800 | 2014–2022 | 214 |
| 2024 | outer | 16,461 | 11,023 | 2014–2023 | 321 |

Selected pretraining durations ranged from 2 to 52 epochs (median 15).

## Results

S is the position/target-balanced rate MAE over frozen transfer-training scales; lower is better. S = mean(S_2023, S_2024) of seed means. Each variant shows its own selected configuration (`c` index into the frozen grid). "Excl." is the flagged-numerator sensitivity. GP MAE is the model's own games forecast, in raw games, on held-out GP labels.

| Variant | Config | 2023 | 2024 | S | S excl. | GP MAE 2023 | GP MAE 2024 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| boosted_tree_h3_destination | c2 | 0.7060 | 0.6781 | **0.6921** | 0.7030 | 2.98 | 3.18 |
| boosted_tree_h3_player | c1 | 0.7035 | 0.6924 | 0.6979 | 0.7088 | 2.94 | 3.08 |
| gru_pretrained_h3_destination | c1 | 0.7235 | 0.6742 | 0.6989 | 0.7142 | 2.81 | 2.85 |
| ridge_h3_destination | c2 | 0.7095 | 0.7007 | 0.7051 | 0.7205 | 2.97 | 3.03 |
| gru_pretrained_h3_player | c1 | 0.7311 | 0.6816 | 0.7064 | 0.7213 | 2.68 | 2.85 |
| ridge_h3_player | c2 | 0.7099 | 0.7033 | 0.7066 | 0.7215 | 2.91 | 3.03 |
| mlp_pretrained_h3_destination | c2 | 0.7391 | 0.6823 | 0.7107 | 0.7314 | 2.78 | 2.82 |
| boosted_tree_h1_player | c1 | 0.7071 | 0.7160 | 0.7116 | 0.7206 | 3.01 | 3.07 |
| mlp_pretrained_h3_player | c1 | 0.7286 | 0.6973 | 0.7130 | 0.7296 | 2.82 | 2.84 |
| boosted_tree_h1_destination | c1 | 0.7207 | 0.7065 | 0.7136 | 0.7252 | 3.10 | 3.10 |
| ridge_h1_destination | c1 | 0.7163 | 0.7132 | 0.7148 | 0.7294 | 3.01 | 3.00 |
| ridge_h1_player | c1 | 0.7182 | 0.7141 | 0.7161 | 0.7310 | 2.92 | 3.01 |
| gru_h3_destination | c1 | 0.7545 | 0.6805 | 0.7175 | 0.7341 | 2.81 | 2.80 |
| mlp_h1_player | c0 | 0.7492 | 0.7034 | 0.7263 | 0.7388 | 2.84 | 2.79 |
| mlp_h3_destination | c1 | 0.7730 | 0.6877 | 0.7304 | 0.7454 | 2.87 | 2.80 |
| mlp_h1_destination | c0 | 0.7624 | 0.7186 | 0.7405 | 0.7545 | 2.97 | 2.79 |
| gru_h3_player | c0 | 0.7840 | 0.6980 | 0.7410 | 0.7541 | 2.93 | 2.81 |
| mlp_h3_player | c1 | 0.7993 | 0.6885 | 0.7439 | 0.7575 | 3.00 | 2.85 |
| constant_median (post hoc) | — | 0.7893 | 0.7835 | 0.7864 | 0.7913 | 2.62 | 2.73 |
| persistence | — | 0.8561 | 0.8413 | 0.8487 | 0.8709 | 3.28 | 3.44 |
| gru_totals_h3_player | c1 | 0.9375 | 0.7903 | 0.8639 | 0.8943 | 2.77 | 2.85 |
| gru_totals_h3_destination | c1 | 0.9246 | 0.8105 | 0.8675 | 0.9031 | 2.78 | 2.81 |
| mlp_totals_h3_destination | c1 | 0.8885 | 0.8599 | 0.8742 | 0.9076 | 2.84 | 2.81 |
| mlp_totals_h3_player | c1 | 0.9970 | 0.8151 | 0.9061 | 0.9398 | 2.90 | 2.93 |

The sensitivity ranking matches the primary ranking at the top. All point differences below are model minus reference S on selected configurations. They carry no uncertainty intervals.

- **Pretraining helps every matrix condition:** MLP player −0.031, MLP destination −0.020, GRU player −0.035, GRU destination −0.019. The gain is mostly in 2023; in 2024 it is −0.016 to −0.005, and +0.009 for MLP player. Pretraining also cut neural seed spread, for example a 2023 seed std of 0.036 (MLP destination, scratch) against 0.010 (pretrained). The 2023 scratch gap partly reflects 18 scratch fits, all in 2023, that stopped at a one-epoch duration (see Limits).
- **GRU vs MLP:** GRU has the lower S in all six matched comparisons. Scratch: player −0.003, destination −0.013. Pretrained: player −0.007, destination −0.012. Totals: player −0.042, destination −0.007. Three of the six reverse in one year (+0.010, +0.003, +0.036).
- **Destination context:** mostly small gains for three-season models (GRU scratch −0.024, MLP scratch −0.014, boosted tree −0.006, ridge −0.002, pretrained −0.002 to −0.008). The GRU totals control (+0.004) and one-season MLP (+0.014) got worse.
- **History length:** three seasons beat one for ridge (−0.010) and boosted trees (−0.014 to −0.022). For scratch MLPs it is mixed: player +0.018, destination −0.010.
- **Tabular vs neural:** the boosted tree h3/destination model has the lowest S. The best neural model (GRU pretrained/destination) has the best 2024 score (0.674) but a worse 2023 score (0.724). No neural condition beats the boosted tree on S.
- **Every rate model beats persistence**, by 0.105–0.157.
- **Constant position median (post hoc, added November 10, 2026 with `scripts/constant_median_baseline.py`).** It gives every held-out player the position's transfer-training median rates and GP. It is not part of the frozen contract and has no intervals. It beats persistence by 0.062, and in both years. Every rate model beats it, by 0.042–0.094: the boosted-tree champion is 12.0% below it. All four totals controls are worse than it. Its GP MAE (2.62 / 2.73) is lower than every model's GP forecast in both years. The median is the best constant under MAE, while the GP heads are trained with Huber loss on log1p G, so this measures MAE only.

### Totals-plus-GP control

Predicting totals and dividing by the shared converter's GP is **much worse** than predicting rates directly, by 0.12–0.16 S. All four selected totals conditions are also worse than persistence. A check of `predictions.jsonl` confirms that the rates equal predicted totals divided by converter GP exactly. Mean totals forecasts are close to the truth; for WR 2024 yards, the mean over the four totals variants is 261 vs 246 realized.

The loss comes from the **conversion**, not from GP bias alone. The diagnostic below shows pooled yards/G MAE on held-out rate pairs, as seed means for the selected destination-aware totals models. It is post hoc and not part of the frozen contract.

| Model | Year | ÷ converter GP (frozen) | ÷ model's own GP head | ÷ realized GP (oracle) |
| --- | --- | ---: | ---: | ---: |
| gru_totals_h3_destination | 2023 | 38.2 | 30.1 | 63.2 |
| gru_totals_h3_destination | 2024 | 32.4 | 28.6 | 65.4 |
| mlp_totals_h3_destination | 2023 | 33.2 | 28.7 | 56.2 |
| mlp_totals_h3_destination | 2024 | 34.2 | 29.5 | 66.8 |

The own head is floored at 1 game here. The totals model's own GP forecast is jointly fitted with its totals, and dividing by it does better than dividing by the separately fitted converter. Dividing a smoothed totals forecast by realized GP is worst, because it amplifies errors for low-GP players. So the ratio of two independently fitted point forecasts is the problem. The converter is frozen and was chosen only on its GP error, so this is not a tuning choice and the own-head variant is not promoted. It matters for R4, which converts the original totals forecasts with the same converter: that comparison inherits this conversion penalty.

### Shared GP converter

| Fold | Alpha (internal-validation GP MAE) | Held-out GP MAE | Clipped at 1 | Clipped at 14 |
| --- | --- | ---: | ---: | ---: |
| 2023 | 10 (3.38 / **3.19** / 3.37 for α 1/10/100) | 3.14 | 0.000 | 0.003 |
| 2024 | 10 (3.21 / **3.14** / 3.23) | 3.06 | 0.000 | 0.002 |

The neural models' auxiliary GP heads (2.68–3.00 MAE) beat the converter in both years. The tabular GP regressors are mixed: four boosted-tree variants are worse than the converter in 2024 (3.07–3.18). Every model beats persistence (3.28–3.44), but none beats the post hoc constant position median (2.62 / 2.73). GP is conditional on the label-qualified cohort (see the [R2 doc](regular_season_rate_dataset.md)) and is a secondary target.

### Raw MAE by position (seed means; count/G / yards/G)

| Variant | Year | QB | RB | WR | TE |
| --- | --- | --- | --- | --- | --- |
| persistence | 2023 | 12.85 / 91.4 | 5.49 / 28.4 | 1.45 / 19.7 | 0.77 / 8.9 |
| persistence | 2024 | 11.90 / 92.7 | 4.40 / 23.9 | 1.55 / 20.7 | 0.81 / 9.2 |
| boosted_tree_h3_destination | 2023 | 9.53 / 68.1 | 4.38 / 23.1 | 1.20 / 16.9 | 0.72 / 8.7 |
| boosted_tree_h3_destination | 2024 | 9.87 / 77.4 | 3.88 / 19.9 | 1.09 / 14.8 | 0.63 / 8.3 |
| gru_pretrained_h3_destination | 2023 | 8.41 / 65.0 | 4.57 / 24.6 | 1.18 / 16.7 | 0.84 / 9.8 |
| gru_pretrained_h3_destination | 2024 | 9.19 / 72.7 | 3.69 / 19.4 | 1.15 / 15.5 | 0.65 / 8.8 |

Held-out rate pairs: 53/48/119/42 (2023) and 66/66/144/58 (2024) for QB/RB/WR/TE. Every held-out row received a prediction. RMSE, seed-level and per-candidate errors are in `run.json`.

## Limits

- **No uncertainty yet.** These are point differences on 262 and 334 held-out pairs. Many matrix gaps (0.002–0.03) are within the seed std, which reaches 0.044 for scratch rate models and 0.065 for the totals control. R4 adds athlete- and destination-grouped paired intervals.
- **Selection is on the development folds**, so the selected scores are optimistic, and more so for variants with more candidates.
- **Boosted-tree seeds have no effect.** With no subsampling or early stopping, `random_state` changes nothing, so tree seed std is 0 and two thirds of tree fits are redundant. This follows the frozen contract.
- **Pretraining corpora contain earlier same-school seasons of held-out athletes** (193–321 athletes). This is allowed by the cutoff rules; R4 purges them.
- 19 of 252 neural transfer fits selected a duration of one epoch, all in 2023: 18 scratch and 1 pretrained. Early stopping on the 2022 internal validation found no improvement after epoch 1 for those fits. This weakens the 2023 scratch baselines and inflates the 2023 pretraining gain.
- **Runner edge cases** found in post-run review: a failure in final selection would leave `run.json` as `running` rather than `failed`, and the last budget check writes `complete` before raising. Neither triggered here (0.444 of 12 hours used). Verify does not itself cross-check each pretrained fit's encoder hash against its pretraining record; a one-off check confirmed all 72 links. They remain in `run_rates.py`, which R4 left unchanged so that this run still verifies; the [R4 runner](regular_season_rate_robustness.md) has its own failure path.
- The 2023 internal TE scale rests on five 2021 pairs (see the [support check](regular_season_rate_support.md)).
- The inner converter for totals-control duration selection is the selected alpha refit on internal transfer training. Alpha selection itself uses internal-validation GP labels, as frozen.
