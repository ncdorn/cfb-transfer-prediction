# Rate GRU athlete-grouped shuffled split

Run November 10, 2026 on the frozen `regular-season-rates-v1` dataset, with no API requests. The four selected [R3](regular_season_rate_development.md) rate GRUs (scratch/pretrained × player/destination) were retrained on shuffled 80/20 splits of the pooled 2021–2024 transfer pairs, **holding out whole athletes**. Every GRU scored much lower error than its time-based (temporal) R3 result on the same evaluation scales: the pretrained destination-aware GRU scored **0.6676** against **0.7066**. Lower is better. The comparison is descriptive and not paired, the shuffled splits are not forecasts, and **2025 remains unevaluated**. No configuration is promoted.

## Protocol

[`config/rate_gru_random_split_80_20_diagnostic.json`](../config/rate_gru_random_split_80_20_diagnostic.json) pools the 2024 fold's `transfer_train` and `heldout` IDs: 1,207 transfer pairs, a superset of the 2023 fold's. `StratifiedGroupKFold` with five folds, stratified by position and grouped by `player_id`, takes its first fold as the development set for split seeds 0/1/2. These are the same partitions as the [Phase 3 GRU diagnostic](gru_random_split_diagnostic.md), because both datasets share example IDs and the splitter.

| Split | Training | Development | Dev rows QB/RB/WR/TE | Dev rate pairs QB/RB/WR/TE | Dev rows 2021/2022/2023/2024 |
| --- | ---: | ---: | --- | --- | --- |
| 0 | 965 | 242 | 56/48/104/34 | 37/35/82/24 | 30/52/64/96 |
| 1 | 966 | 241 | 55/48/103/35 | 34/36/81/24 | 32/42/66/101 |
| 2 | 966 | 241 | 55/48/103/35 | 33/32/79/25 | 23/58/60/100 |

Scoring uses only complete rate pairs, so 178/175/169 development rows are scored per split, compared with 262/334 in the R3 held-out seasons.

**Purge.** Development athletes are removed from transfer training and from the 2024 fold's same-school corpus (outcomes 2014–2023), which supplies both normalization moments and pretraining. Their same-school rows can include post-transfer seasons whose histories hold the held-out outcome. The purge removes 321–373 of 16,461 corpus rows. A ten-fold athlete-grouped split inside training (seed: outer seed plus 10,000) gives about 868/97 internal pairs for duration selection, and internal-validation athletes are also removed from the internal corpora. Each recorded pretraining corpus has zero overlap with development athletes.

**Training.** The runner calls R3's own `pretrain` and `neural_fit` on these partitions. The loss, target weights, epoch ceilings (200 transfer, 100 pretraining), patience 20, seeds 0/1/2, transforms and fine-tuning path are all unchanged. Treatments must equal the R3 selections: scratch player width 24 (3,852 parameters), scratch destination width 48 (15,228), and both pretrained variants at width 48, sharing one encoder per split, seed and stage. Pretraining durations are selected on the purged 2023 same-school season and range from 6 to 23 epochs.

**Scales.** Early stopping uses rate scales from internal training. Reported scores use the 2024 fold's frozen transfer-training rate scales. Each R3 temporal reference is recomputed from its saved seed-mean MAEs on those same scales, giving the mean of the two years.

## Results

S is the position/target-balanced rate MAE on common 2024 scales; lower is better. Results average individual-model scores over model seeds and then split seeds; they are not ensemble predictions.

| Model | Temporal 2023 | Temporal 2024 | Temporal mean | Grouped dev | Split SD | Seed SD | GP MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GRU scratch, player | 0.8023 | 0.6980 | 0.7502 | 0.6799 | 0.0094 | 0.0060 | 2.71 |
| GRU scratch, destination | 0.7712 | 0.6805 | 0.7259 | 0.6717 | 0.0155 | 0.0037 | 2.76 |
| GRU pretrained, player | 0.7466 | 0.6816 | 0.7141 | 0.6695 | 0.0128 | 0.0059 | 2.70 |
| GRU pretrained, destination | 0.7390 | 0.6742 | 0.7066 | **0.6676** | 0.0229 | 0.0079 | 2.74 |
| Persistence | 0.8761 | 0.8413 | 0.8587 | 0.8647 | 0.0322 | – | 3.64 |

The published R3 S values (0.7410/0.7175/0.7064/0.6989/0.8487) use each fold's own scales and are not directly comparable. In this table, "split SD" is the SD of the three seed-averaged split scores, and "seed SD" is the mean within-split model-seed SD.

| Split seed | Scratch player | Scratch destination | Pretrained player | Pretrained destination | Persistence |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.6666 | 0.6593 | 0.6536 | 0.6463 | 0.8251 |
| 1 | 0.6876 | 0.6935 | 0.6849 | 0.6994 | 0.9039 |
| 2 | 0.6855 | 0.6623 | 0.6700 | 0.6569 | 0.8652 |

- **Every GRU improves on its temporal mean**, by 5.5% (pretrained destination) to 9.4% (scratch player). Persistence is slightly harder on these development sets (0.8647 vs 0.8587). The pretrained destination-aware GRU is 22.8% below persistence here, against 17.7% temporally.
- **The gain is mostly against the 2023 fold.** The grouped scores (0.668–0.680) are close to the temporal 2024 scores (0.674–0.698) but far below 2023 (0.739–0.802). The 2023 temporal fold trains on only 406 transfer pairs (2021–2022), compared with 748 for 2024 and about 966 here. It also had the one-epoch scratch durations noted in R3. More transfer training rows are the most likely driver, but the year mix, rows and duration partitions also differ, so this does not isolate the effect of training size.
- **Ordering is preserved:** pretraining and destination context each still help, but the gaps shrink. The pretrained-minus-scratch gap is −0.010 (player) and −0.004 (destination), against −0.036 and −0.019 temporally on these scales. The gaps are within split variability, and split 1 reverses both destination comparisons.
- **The grouped split is stricter than R3 about athlete overlap.** It purges held-out athletes, which R3 did not. [R4's athlete purge](regular_season_rate_robustness.md) made the temporal pretrained destination-aware GRU worse by 0.026 on frozen scales. An unpurged temporal reference therefore, if anything, understates the grouped gain.
- Split 1 is hardest for every model (persistence 0.904). With 24–25 TE and 33–37 QB rate pairs per split, a few cases move the score.

Pretrained destination-aware development MAEs (count/G / yards/G), averaged over split and model seeds: QB 8.26 / 66.2, RB 3.73 / 21.2, WR 1.20 / 16.6, TE 0.66 / 7.8. Persistence: QB 11.82 / 87.6, RB 5.01 / 27.5, WR 1.52 / 20.3, TE 0.86 / 9.0. The flagged-numerator sensitivity S is within 0.007 of the primary S for every model. The R3 tabular models (boosted tree S 0.6921 on its own fold scales) were not rerun, so this does not say whether GRUs overtake them on shuffled splits.

## Interpretation and limits

- **This is not a forecast.** A 2021 development athlete is predicted by models trained and pretrained on outcomes through 2023. The temporal R3/R4 results remain the forecasting evidence.
- **Destination leakage remains.** Destination features are the destination team's prior-season totals, so a development athlete's season-Y production at team T is aggregated into the features of training pairs entering T in season Y+1. Athlete grouping cannot block this; it affects only the destination-aware models.
- **Small comparison.** These are three overlapping splits, not cross-validation folds, and there are no paired intervals.
- **Possible next step.** The result suggests the temporal 2023 fold is training-starved. A cleaner, still prospective follow-up would refit for the 2025 forecast on all 2021–2024 transfers, rather than adopting shuffled splits for model selection.

## Reproduce and inspect

```sh
LOKY_MAX_CPU_COUNT=1 .venv/bin/python scripts/diagnose_rate_gru_random_split.py \
  --prior-run outputs/phase3/random_split_80_20_diagnostic/run.json
LOKY_MAX_CPU_COUNT=1 .venv/bin/python -m unittest discover -s tests -p 'test_rate_gru_random_split.py' -v
```

`--reference-run` defaults to the R3 `outputs/regular_season_rates/development/run.json`. `--prior-run` carries cumulative compute; the latest completed run was the Phase 3 GRU split diagnostic (0.4886 hours). The pilot estimated a 0.267-hour ceiling with a 2× margin. The run took **121 seconds (0.034 hours)**, bringing cumulative development use to **0.5223 of 12 CPU hours**. Later runs should pass this report as `--prior-run`. Use a new `--output-dir` for repeats; existing directories are rejected. A failure during training writes `run.json` with `status: failed` and the compute spent. Failures in partitioning or the pilot (about half a second) happen before the output directory exists and are not recorded.

Ignored artifacts are under `outputs/regular_season_rates/random_split_80_20_diagnostic/`:

- `run.json`: partitions with exact IDs, purge counts, inner scales, fits, curves, durations, pretraining reports, the temporal reference, script hashes and compute.
- `predictions.jsonl`: rows are keyed by `split_seed` and carry `outcome_year`.
- 36 fine-tuned and 18 pretraining checkpoints.

The three tests cover athlete purging of every partition and corpus, determinism, rejection of unselected configurations, and a synthetic end-to-end run that reloads every checkpoint, checks its fitted preprocessing, and reproduces saved predictions.

## Follow-up: rates-v2 with the tuned GRU settings

Run November 11, 2026 on `regular-season-rates-v2`, after the [GRU fine-tuning search](regular_season_rate_gru_tuning.md) adopted encoder learning rate × 0.1 with weight decay 0.1 for both pretrained GRUs. The question: does the temporal tuning gain (about −0.013 S) hold when transfer training is not scarce, and does it make shuffling worthwhile? **Short answer: the gain mostly disappears, and the GRU ranking changes.** 2025 remains unevaluated, and nothing is promoted or demoted.

[`config/rate_gru_random_split_80_20_v2_tuned_diagnostic.json`](../config/rate_gru_random_split_80_20_v2_tuned_diagnostic.json) runs six treatments on the same three athlete-grouped splits, with the same purge and the same protocol as above:

- the four rates-v2 R3 GRU selections: scratch player c1, scratch destination c1, pretrained player c0 and pretrained destination c1;
- the two adopted tuned GRUs: pretrained player c8 and pretrained destination c7.

As in the tuning search, a tuned candidate is pretrained with its base R3 configuration's encoder recipe (c8 with c2's, c7 with c1's). Only fine-tuning uses the tuned settings. On each split and seed, a tuned candidate shares its encoder with any R3 treatment of the same base. Scored rate pairs are 183/182/180 per split. Scores use the rates-v2 2024 fold's frozen scales, and temporal references are recomputed on those scales: R3 from the rates-v2 R3 run, tuned from the tuning report's `tuned_raw_by_position`.

| Model | Temporal 2023 | Temporal 2024 | Temporal mean | Grouped dev | Split SD | Seed SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R3 scratch, player (c1) | 0.7704 | 0.6785 | 0.7244 | 0.6694 | 0.0215 | 0.0086 |
| R3 scratch, destination (c1) | 0.7748 | 0.6811 | 0.7280 | 0.6720 | 0.0163 | 0.0069 |
| R3 pretrained, player (c0) | 0.7439 | 0.6865 | 0.7152 | 0.6738 | 0.0162 | 0.0085 |
| R3 pretrained, destination (c1) | 0.7516 | 0.6842 | 0.7179 | 0.6695 | 0.0299 | 0.0080 |
| Tuned pretrained, player (c8) | 0.7273 | 0.6776 | 0.7025 | 0.6708 | 0.0298 | 0.0058 |
| Tuned pretrained, destination (c7) | 0.7317 | 0.6795 | 0.7056 | **0.6632** | 0.0250 | 0.0047 |
| Persistence | 0.8510 | 0.8448 | 0.8479 | 0.8465 | 0.0238 | – |

Paired differences on identical development rows (model minus reference, seed-mean S per split):

| Comparison | Split 0 | Split 1 | Split 2 | Mean | Temporal |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tuned − R3, pretrained player | −0.0164 | +0.0219 | −0.0144 | −0.0030 | −0.0127 |
| Tuned − R3, pretrained destination | +0.0016 | −0.0112 | −0.0092 | −0.0062 | −0.0123 |
| Pretrained − scratch, player (R3) | +0.0118 | +0.0028 | −0.0015 | +0.0044 | −0.0092 |
| Pretrained − scratch, destination (R3) | −0.0167 | +0.0165 | −0.0073 | −0.0025 | −0.0101 |

- **The tuning gain shrinks** to −0.003 (player) and −0.006 (destination), about a quarter and a half of the temporal gain. Each is smaller than the split SD (0.016–0.030) and changes sign across splits. Six of nine split/seed pairs favor the tuned model for each variant. This matches the reading that a slower encoder learning rate mainly helps when fine-tuning data is scarce, as in the 2023 fold.
- **This is not a clean confirmation.** About two-thirds of the development rows are 2023–2024 transfers, the same rows that selected the tuned configurations, and yet the gain still shrinks.
- **The pretraining gain also mostly disappears.** It is +0.004 (player) and −0.003 (destination), against −0.009 and −0.010 temporally. With about 966 transfer training pairs, the scratch player GRU (0.6694) scores lower than both pretrained player GRUs (R3 0.6738, tuned 0.6708).
- **The temporal champion is not the best shuffled GRU.** The tuned pretrained player GRU, the declared champion, ranks fourth of six GRUs here. The tuned destination-aware GRU is lowest (0.6632). The spread across all six GRUs (0.0106) is within split variability, so no ranking is established.
- **The tuned player GRU trains much longer.** Its selected durations are 15–129 epochs (median 71), against 10–49 for R3 c0. The slower encoder needs more epochs once there are more transfer rows.

**Does this make shuffling worthwhile?** Not for model selection. It does not show that the tuned settings are better, and the temporal folds remain the forecasting evidence. What it does suggest is relevant to R5: the final 2025 model will be refit on all 2021–2024 transfers, which is about this regime. There, the tuning and pretraining advantages measured on the data-starved 2023 fold may largely vanish. The R5 contract should therefore expect the GRU-versus-boosted-tree near-tie to stay a tie, not a GRU win. The boosted tree was not rerun here.

### Reproduce

```sh
LOKY_MAX_CPU_COUNT=1 .venv/bin/python scripts/diagnose_rate_gru_random_split.py \
  --config config/rate_gru_random_split_80_20_v2_tuned_diagnostic.json \
  --dataset-dir data/processed/regular_season_rates/rates-v2 \
  --reference-run outputs/regular_season_rates/rates_v2/development/run.json \
  --prior-run outputs/regular_season_rates/rates_v2/gru_tuning/run.json \
  --output-dir outputs/regular_season_rates/rates_v2/random_split_80_20_tuned
```

The runner now accepts named treatments with `source: "r3"` or `"tuning"`. Treatments without these fields are R3 selections named by variant, which is the form of the rates-v1 config. The changes:

- **Tuned treatments:** the runner reads the tuning config, run and report named in the config. It requires the tuning run to be complete, hash-bound to that config and report, and bound to the same R3 run. It also requires the treatment to be the adopted index, with matching settings and no dropout.
- **Compute check:** `--prior-run` must carry at least the tuning run's cumulative hours.
- **`comparisons`:** this optional config key adds per-split paired differences.
- **v1 provenance:** the rates-v1 run above used the earlier runner revision, identified by its recorded script hash.

**Compute and outputs:** 54 pretraining fits (three base encoders × two stages × nine split/seeds) and 54 fine-tunes. The run took **420 seconds (0.117 hours)** against a 0.72-hour 2× estimate, bringing the shared ledger to **1.318 of 12 hours**. This run's `outputs/regular_season_rates/rates_v2/random_split_80_20_tuned/run.json` is the ledger tip. Each pretraining corpus has zero development-athlete overlap. Two new tests cover a tuned treatment sharing its base encoder with paired differences, and rejection of unadopted tuning or a compute chain shorter than the tuning run.
