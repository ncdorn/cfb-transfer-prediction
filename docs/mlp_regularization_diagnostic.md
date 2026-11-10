# Smaller MLPs and stronger weight decay

Run October 20, 2026 after the [hidden-layer experiments](mlp_depth_diagnostic.md). This predeclared 3×3 grid tests hidden widths **8, 16, 32** and AdamW weight decay **0.01, 0.1, 1.0**. The existing width-32 / decay-0.01 model is the control; eight settings are new.

All models retain two player-encoder hidden layers, one fusion hidden layer, and the parallel one-layer destination encoder: three hidden layers along the player-to-output path. The same width is used throughout each model. Learning rate 0.001, input fields, one-season history, destination context, target masks/scales, masked Huber loss, batch size 64, and seeds 0/1/2 remain fixed.

Training duration is selected chronologically inside each outer training fold, with patience 20 and a 200-epoch ceiling, followed by a fresh outer refit for that duration. Internal preprocessing stops before internal validation; outer preprocessing stops before outer validation. The same 342 development transfers in 2023 and 459 in 2024 are retained. No new feature, label, dependency, or API request is introduced.

## Results

Position-balanced normalized yards MAE, using the same fold-specific evaluation scales for training and development. Scores average seeds and then years equally. Lower is better.

| Width | Weight decay | Parameters | Training | Dev 2023 | Dev 2024 | Dev mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 0.01 | 488 | 0.6470 | 0.6515 | 0.6536 | 0.6526 |
| 8 | 0.1 | 488 | 0.6484 | 0.6507 | 0.6510 | 0.6508 |
| 8 | 1.0 | 488 | 0.6604 | 0.6550 | 0.6502 | 0.6526 |
| 16 | 0.01 | 1,352 | 0.6169 | 0.6309 | 0.6528 | 0.6419 |
| 16 | 0.1 | 1,352 | 0.6194 | 0.6302 | 0.6569 | 0.6436 |
| 16 | 1.0 | 1,352 | 0.6303 | 0.6246 | 0.6530 | 0.6388 |
| 32, original | 0.01 | 4,232 | 0.6221 | 0.6267 | 0.6497 | 0.6382 |
| 32 | 0.1 | 4,232 | 0.6232 | 0.6259 | 0.6493 | **0.6376** |
| 32 | 1.0 | 4,232 | 0.6293 | 0.6278 | 0.6504 | 0.6391 |

Width 32 with decay 0.1 is the best setting in this grid. Its development difference from the original is **-0.000568**, about **0.09% lower error**. Both development years improve slightly. The paired athlete-bootstrap 95% percentile interval is [-0.001142, -0.000018]. The interval does not account for configuration selection or repeated tuning, so it does not confirm a final-test improvement. The numerical gain is tiny.

Width 16 with decay 1.0 offers a compact candidate: 1,352 parameters, about **68% fewer** than the original, with development score 0.6388 versus 0.6382. Its paired difference is +0.000623, interval [-0.003272, +0.004303]. These similar point estimates do not establish statistical equivalence. Width 8 performs worse across all three regularization settings. Stronger regularization is not uniformly helpful: decay 1.0 helps the 16-unit model more than decay 0.1, while decay 0.1 is preferable at width 32.

All intervals use 1,000 paired athlete-cluster resamples across development years, holding evaluation scales fixed and preserving equal year/position weighting. Configurations were fixed before these runs, but this entire search follows earlier development-set inspection. This is an exploratory search confined to the destination-aware one-season MLP; it does not create a matched comparison against player-only or pretrained models with equal tuning budgets.

Keep the original benchmark outputs intact. Record width 32 / decay 0.1 as the best candidate from this grid and width 16 / decay 1.0 as a compact alternative. No final configuration or checkpoint is automatically promoted. **2025 remains unevaluated.**

## Reproduce and inspect

The sweep reuses the existing diagnostic runner without modifying training code. Three width-specific configuration files keep each batch within the runner's three-treatment limit. Their targeted cumulative configuration caps advance from the prior ten to thirteen, sixteen, and eighteen. The parameter, epoch, and shared 12-hour development ceilings remain unchanged.

```sh
LOKY_MAX_CPU_COUNT=1 .venv/bin/python scripts/diagnose_mlp_bias.py \
  --config config/mlp_regularization_width8.json \
  --prior-run outputs/phase2/two_layer_diagnostic/run.json \
  --output-dir outputs/phase2/regularization_width8
LOKY_MAX_CPU_COUNT=1 .venv/bin/python scripts/diagnose_mlp_bias.py \
  --config config/mlp_regularization_width16.json \
  --prior-run outputs/phase2/regularization_width8/run.json \
  --output-dir outputs/phase2/regularization_width16
LOKY_MAX_CPU_COUNT=1 .venv/bin/python scripts/diagnose_mlp_bias.py \
  --config config/mlp_regularization_width32.json \
  --prior-run outputs/phase2/regularization_width16/run.json \
  --output-dir outputs/phase2/regularization_width32
```

Each batch pilots its configured width, verifies the dataset and original checkpoints, and reproduces all six baseline development scores as part of the comparison. Use new output directories for repeat runs and carry forward the latest `run.json` through `--prior-run` for cumulative accounting.

The eight settings produce **48 new outer refits**, each with an internal duration-selection fit. All 48 checkpoint hashes were verified, all checkpoints were reloaded, and their predictions reproduced the saved example IDs/order and values. The three batches took 19.38 seconds combined; baseline and all diagnostics now total **0.0201 CPU device-hours**. Existing pipeline tests were not repeated because no training code changed; verification exercised every new configuration and checkpoint directly.

Ignored `outputs/phase2/regularization_width{8,16,32}/` directories contain settings, preprocessing provenance, internal learning curves, durations, per-position/target training and development errors, seed metrics, paired intervals, checkpoint/prediction hashes, and cumulative accounting. `outputs/phase2/regularization_summary.json` consolidates the nine grid cells and fingerprints the three source reports.
