# MLP shuffled split comparisons

Run October 20, 2026 using the frozen retrospective-v1 CFBD dataset, with no API requests. Pooling the Phase 2 transfer training and development season pairs and shuffling them **did not improve mean development performance** for the three-hidden-layer, width-32 MLP. The latest best setting, AdamW weight decay 0.1, scored **0.6774**, compared with **0.6571** for its temporal results expressed on the same evaluation scales. Lower is better. This difference is descriptive, not a paired estimate on identical evaluation examples.

## Protocol

The union of both development folds' transfer training and held-out IDs contains **1,207 unique pairs**: 147 from 2021, 259 from 2022, 342 from 2023, and 459 from 2024. Repeated IDs across rolling folds are deduplicated. Same-school pairs are not added to scratch-model training, and **2025 remains unevaluated**.

[`config/mlp_random_split_diagnostic.json`](../config/mlp_random_split_diagnostic.json) fixes three position-stratified shuffled splits, using split seeds 0/1/2. Each has **1,086 training pairs and 121 development pairs**; the development position counts are QB 28, RB 24, WR 52, and TE 17. Each split trains model seeds 0/1/2 for both existing settings: original decay 0.01 and the latest best decay 0.1. Results average individual-model scores over model seeds and then split seeds; they are not ensemble predictions. These splits can overlap and are not cross-validation folds.

The architecture, one-season player inputs, destination context, width 32, learning rate 0.001, batch size 64, masked standardized Huber loss, and position-specific output heads are unchanged. Networks have 4,232 parameters. Unknown labels retain their existing masks.

For duration selection, another position-stratified 90/10 split inside each outer training partition produces 977 internal training and 109 internal validation pairs. Its seed is the outer split seed plus 10,000. Select the earliest minimum internal primary score with patience 20 and a 200-epoch ceiling, then restart from the same model seed and refit on all 1,086 training pairs for that duration. The outer development labels never choose epochs. Selected durations range from 5–20 epochs for decay 0.01 and 6–32 for decay 0.1.

Player-feature and target normalization use the **fixed 16,461 same-school examples from the original 2024 fold's pretraining partition**, with outcomes through 2023. These statistics are shared across random splits and internal/outer fits; no weights are pretrained. Destination normalization uses only the respective internal or outer transfer training partition. No held-out transfer target is used to fit transformations. This retains the existing same-school normalization convention rather than switching to transfer-only normalization. The original 2023 temporal model used an earlier same-school corpus; its fitted model is preserved.

All random-split scores use the original 2024 fold's fixed position yards standard deviations. For comparison, existing temporal model scores are recomputed from saved per-position errors using these same scales, averaging the two development years equally. **The previously published 0.6382/0.6376 scores use each temporal fold's own scales and should not be compared directly with the new random-split scores.** Mixed-year random development scores average rows within position, rather than separately weighting each year. Different evaluation rows, training sizes, year mixtures, normalization corpora for the 2023 control, and duration-selection partitions prevent interpreting this as a controlled estimate of the effect of shuffling alone.

## Results

Position-balanced normalized yards MAE, all using the common 2024 evaluation scales:

| Model setting | Temporal training | Temporal dev | Random training | Random dev |
| --- | ---: | ---: | ---: | ---: |
| Original, decay 0.01 | 0.6423 | 0.6577 | 0.6378 | 0.6768 |
| Latest best, decay 0.1 | 0.6435 | 0.6571 | 0.6343 | 0.6774 |

The latest best setting's shuffled mean is about **3.1% higher error** than its temporal reference. The two decay settings remain very similar. Random-split persistence scores 0.7323 on average; the decay-0.1 MLP is about 7.5% below it.

| Split seed | Original MLP dev | Decay-0.1 MLP dev | Persistence dev |
| --- | ---: | ---: | ---: |
| 0 | 0.5969 | 0.5958 | 0.5788 |
| 1 | 0.6887 | 0.6871 | 0.7716 |
| 2 | 0.7448 | 0.7493 | 0.8464 |
| Mean | 0.6768 | 0.6774 | 0.7323 |

The decay-0.1 standard deviation across the three seed-averaged split scores is 0.0631. This is descriptive split variability, not a confidence interval. A single split could give a very different impression: split 0 looks better than the temporal reference, while splits 1 and 2 look worse. With only 17 tight ends per development split and equal position weighting, a few high-error cases can noticeably affect the score. The stronger-decay model's development yards MAEs, averaged over split/model seeds, are QB 729.56, RB 223.84, WR 203.64, and TE 131.76.

This is the requested **season-pair split**, so different seasons for one athlete may cross partitions. Splits 0/1/2 share 24/21/27 athletes between training and development, covering 25/21/27 development rows. Later training seasons can also follow an earlier development season or include its outcome in a later pair's history. The experiment therefore measures retrospective mixed-year prediction, not prospective forecasting or generalization to unseen athletes. The temporal benchmark remains the main forecasting evaluation; no configuration is promoted by this experiment.

## Reproduce and inspect

From the repository root, with the existing Phase 1 dataset and width-32 regularization run present:

```sh
LOKY_MAX_CPU_COUNT=1 .venv/bin/python scripts/diagnose_mlp_random_split.py
LOKY_MAX_CPU_COUNT=1 .venv/bin/python -m unittest discover -s tests -p 'test_mlp_random_split.py' -v
LOKY_MAX_CPU_COUNT=1 .venv/bin/python -m unittest discover -s tests -p 'test_phase2.py' -v
```

Use a new `--output-dir` for repeat training; the runner rejects existing output directories. `--prior-run` defaults to `outputs/phase2/regularization_width32/run.json`, preserving its dataset provenance, temporal reference metrics, and cumulative compute accounting. These are two previously explored settings, so the existing targeted configuration count remains eighteen. A five-epoch throughput pilot checks the remaining shared budget before the experiment.

The experiment took **5.05 seconds**, bringing recorded cumulative baseline/diagnostic consumption to **0.0215 CPU device-hours**. Both new tests and all ten existing Phase 2 tests passed. Verification reloaded all **18 new checkpoints**, confirmed their hashes and exact saved prediction values/order and metrics, and checked the unchanged prior and original baseline report hashes.

Ignored local artifacts under `outputs/phase2/random_split_diagnostic/` contain `run.json`, `predictions.jsonl`, and `checkpoints/`. The report includes exact outer/internal partition IDs, year/position counts, athlete overlap, settings, preprocessing provenance, learning curves, selected durations, per-position count/yard errors, common-scale temporal references, and source/data/checkpoint hashes. No original results, dataset files, dependency settings, or final-test outputs were changed.

## Follow-up: 80/20 with stronger regularization

Also run October 20, 2026. [`config/mlp_random_split_80_20_diagnostic.json`](../config/mlp_random_split_80_20_diagnostic.json) changes the outer development fraction to 0.2 and compares the existing width-32 weight-decay settings **0.1 and 1.0** on identical partitions. All other training choices, split/model seeds, and normalization/evaluation scales remain as above. Decay 1.0 is a tenfold increase from 0.1 and was already explored in the temporal grid; this adds no new hyperparameter settings.

Each outer split contains **965 training and 242 development pairs**, with development counts QB 56, RB 48, WR 103, and TE 35. Internal duration selection retains its 90/10 ratio, now 868/97 pairs, and refits use all 965 outer training pairs. Thus the larger outer development set remains separate from epoch selection. Selected epochs range from 6–16 for decay 0.1 and 7–48 for decay 1.0.

All scores below use the same common 2024 evaluation scales. Split standard deviations use the three model-seed-averaged development scores with ddof 0.

| Outer split | Weight decay | Training | Dev mean | Dev split SD |
| --- | ---: | ---: | ---: | ---: |
| 90/10, previous | 0.1 | 0.6343 | 0.6774 | 0.0631 |
| 80/20 | 0.1 | 0.6373 | 0.6661 | 0.0328 |
| 80/20 | 1.0 | 0.6388 | **0.6649** | **0.0291** |

| Split seed | Dev, decay 0.1 | Dev, decay 1.0 | Persistence dev |
| --- | ---: | ---: | ---: |
| 0 | 0.6368 | 0.6392 | 0.6698 |
| 1 | 0.6496 | 0.6499 | 0.7211 |
| 2 | 0.7119 | 0.7056 | 0.8251 |

The main reduction in observed split variability comes with the **larger development set**: the standard deviation drops about 48% at unchanged decay 0.1. Increasing decay to 1.0 reduces it another 11% and lowers mean error by only 0.0012 (0.18%). The stronger setting is slightly worse on splits 0/1 and improves on split 2. These are descriptive results from three overlapping random splits, not evidence of a significant improvement or a clean decomposition of variance; changing the split ratio also changes training size and internal duration-selection partitions.

Distinguish split variability from variability caused by model initialization/training order. The mean within-split development-score standard deviation over the three model seeds is **0.0041 at decay 0.1 and 0.0043 at decay 1.0**. Stronger decay did not reduce that measure of training-seed variability. The reduced score spread across outer splits should not be described as a demonstrated reduction in the model's prediction variance.

The 80/20, decay-1.0 mean of 0.6649 is still above the best temporal reference's 0.6571 on common scales. The stronger setting's own temporal reference is 0.6586. Persistence averages 0.7386 on these 80/20 splits. No original temporal result or final configuration is replaced.

Athletes remain ungrouped: splits 0/1/2 share 36/30/39 athletes across training and development, covering 36/30/40 development rows. The retrospective mixed-year interpretation and forecast-cutoff limitations remain unchanged. **2025 remains unevaluated.**

```sh
LOKY_MAX_CPU_COUNT=1 .venv/bin/python scripts/diagnose_mlp_random_split.py \
  --config config/mlp_random_split_80_20_diagnostic.json \
  --prior-run outputs/phase2/random_split_diagnostic/run.json \
  --reference-run outputs/phase2/regularization_width32/run.json \
  --output-dir outputs/phase2/random_split_80_20_diagnostic
```

The runner now accepts `--reference-run` to distinguish the temporal comparison report from the latest `--prior-run` used for cumulative compute accounting. Without it, both roles use `--prior-run`, preserving the original command. Exact source hashes identify which runner version generated each experiment.

The new experiment took **4.80 seconds**, bringing cumulative consumption to **0.0228 CPU device-hours**. The two targeted random-split tests passed, including synthetic end-to-end runs for both 90/10 and 80/20 configurations, as did all ten existing Phase 2 tests. All 18 new checkpoints reproduced their saved predictions exactly, with matching metrics and hashes; the preceding 90/10, regularization, and original baseline reports were preserved. Full artifacts are in ignored `outputs/phase2/random_split_80_20_diagnostic/`.
