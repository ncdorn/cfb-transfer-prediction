# MLP hidden-layer depth experiment

Run October 20, 2026 following the [capacity and training-duration diagnostic](mlp_bias_diagnostic.md). The question is whether additional hidden layers improve training fit and development forecasts beyond the original one-season destination-aware MLP.

## Controlled depth sweep

The predeclared settings are in [`config/mlp_depth_diagnostic.json`](../config/mlp_depth_diagnostic.json). The player encoder retains two hidden layers and the parallel destination encoder retains one. Fusion depth varies from one through four hidden layers, producing **3, 4, 5, and 6 hidden layers along the player-to-output path**. Added fusion layers affect every example, including players whose missing-history representation bypasses the player encoder. Output heads are excluded from the hidden-layer counts.

All hidden layers use width 32 and ReLU. Inputs, destination context, learning rate 0.001, weight decay 0.01, AdamW, batch size 64, target masks/scales, Huber loss, and seeds 0/1/2 remain fixed. The experiment varies depth; parameter count naturally increases with depth. It does not compare equal-parameter architectures or jointly retune width and learning rate.

Unlike the previous fixed-200-epoch stress test, these models follow the original baseline's chronological duration-selection protocol. For each outer fold and seed, select the earliest minimum primary score on the last internal training season, with patience 20 and a 200-epoch ceiling. Fit internal preprocessing strictly before that season. Then refit from scratch on the full outer training partition for the selected duration, with the outer fold's permitted preprocessing. Outer 2023/2024 performance never selects epochs. Reloaded original checkpoints supply the three-layer control; their preprocessing and development scores must reproduce exactly within numerical tolerance.

This adds three configurations to the prior targeted cap of six, for **nine configurations explored for the one-season destination-aware MLP**. The dataset, original Phase 2 settings/results, 100,000-parameter limit, epoch ceilings, and shared 12-hour development allowance remain intact. `--prior-run` links the previous diagnostic so its configuration cap and consumed compute carry forward. The deepest network is piloted before launching the sweep.

## Results

Training and development both use position-balanced normalized yards MAE with the same fold-specific evaluation scales. Scores average the three seeds and then the two years equally. Lower is better.

| Hidden layers on player path | Fusion layers | Parameters | Training | Development |
| --- | ---: | ---: | ---: | ---: |
| 3, original baseline | 1 | 4,232 | 0.6221 | **0.6382** |
| 4 | 2 | 5,288 | 0.6154 | 0.6395 |
| 5 | 3 | 6,344 | **0.6146** | 0.6398 |
| 6 | 4 | 7,400 | 0.6180 | 0.6400 |

| Hidden layers | 2023 train / dev | 2024 train / dev |
| --- | --- | --- |
| 3 | 0.6062 / 0.6267 | 0.6379 / 0.6497 |
| 4 | 0.5995 / 0.6219 | 0.6314 / 0.6572 |
| 5 | 0.5954 / 0.6226 | 0.6338 / 0.6569 |
| 6 | 0.6115 / 0.6226 | 0.6244 / 0.6575 |

Additional depth slightly improves training fit and improves 2023 development scores, but worsens 2024 development scores. None improves the equal-year development average. Paired development-score differences versus the baseline are:

| Hidden layers | Dev difference | Athlete-bootstrap 95% percentile interval |
| --- | ---: | --- |
| 4 | +0.0014 | [-0.0026, +0.0057] |
| 5 | +0.0016 | [-0.0031, +0.0066] |
| 6 | +0.0019 | [-0.0057, +0.0093] |

The intervals use 1,000 paired athlete-cluster resamples across both years, fixed evaluation scales, and equal position/year weighting. They are conditional development analyses and exclude original model-selection uncertainty and repeated-experiment effects. Their overlap with zero leaves small benefits or harms unresolved. Seed variation also increases for the deepest 2024 fits; its score standard deviation is 0.0229, compared with 0.0025 for the original baseline.

These results support retaining the original three-layer baseline under the tested optimizer/input contract. They do not establish that all deeper networks would fail, or that high bias is absent. The achievable error with these predictors remains unknown, and optimization or verified feature changes could produce different outcomes. The fixed-budget width stress test and the early-stopped depth sweep answer different questions.

No model is automatically promoted. **2025 remains unevaluated.**

## Reproduce

With Phase 1, Phase 2 baseline outputs, and the prior bias diagnostic available:

```sh
LOKY_MAX_CPU_COUNT=1 .venv/bin/python scripts/diagnose_mlp_bias.py \
  --config config/mlp_depth_diagnostic.json \
  --prior-run outputs/phase2/bias_diagnostic/run.json \
  --output-dir outputs/phase2/depth_diagnostic
LOKY_MAX_CPU_COUNT=1 .venv/bin/python -m unittest discover -s tests -v
```

Repeat runs require a new output directory and should pass the latest diagnostic's `run.json` through `--prior-run` to account for cumulative consumption. Outputs include all 18 new outer-fit checkpoints, six reloaded baseline evaluations, predictions, internal validation curves, selected durations, fitted preprocessing, per-position/target training/development errors, hashes, budget revisions, pilot timings, and paired comparisons. The run took **5.99 seconds**, bringing baseline plus both diagnostics to **0.0143 CPU device-hours**.

`Network` accepts `fusion_hidden_layers`, defaulting to one for existing checkpoints and configurations. The shared training function accepts the same optional configuration field. Nonpositive or noninteger depths raise an error. The diagnostic runner accepts `duration_selection: "chronological_internal"`; existing diagnostic configurations retain the fixed-epoch protocol when this field is absent. No dependencies or API requests are added.

## Follow-up: two hidden layers

The subsequent two-layer experiment removes one player-encoder layer, retaining one fusion layer and the parallel one-layer destination encoder. Both player-to-output and destination-to-output paths now have two hidden layers. Width 32, learning rate 0.001, weight decay 0.01, data, loss, seeds, and chronological duration selection remain the same. [`config/mlp_two_layer_diagnostic.json`](../config/mlp_two_layer_diagnostic.json) predeclares this single additional treatment, extending the targeted cumulative configuration cap from nine to ten while preserving the original Phase 1 and Phase 2 configurations.

| Model | Parameters | Training | Development |
| --- | ---: | ---: | ---: |
| Two hidden layers | 3,176 | 0.6335 | 0.6603 |
| Original three hidden layers | 4,232 | 0.6221 | **0.6382** |

The two-layer model's 2023 train/dev scores are 0.6425/0.6650, and its 2024 scores are 0.6245/0.6555. Its development average is worse in both years. The paired development difference versus the original is +0.0221, with an athlete-bootstrap 95% percentile interval of [+0.0141, +0.0299], subject to the development-selection limits above. Its selected epochs for seeds 0/1/2 are 50/1/41 for the 2023 fold and 39/38/25 for the 2024 fold. One seed selecting a single epoch illustrates sensitivity to the small chronological internal validation cohort; this run does not establish that every two-layer optimizer configuration would perform worse.

The experiment took 1.60 seconds, bringing reported cumulative development consumption to 0.0147 CPU device-hours. Its six new refits, six reloaded controls, internal selection curves, checkpoints, and predictions are saved under ignored `outputs/phase2/two_layer_diagnostic/`. No model is promoted, and 2025 remains held out.

```sh
LOKY_MAX_CPU_COUNT=1 .venv/bin/python scripts/diagnose_mlp_bias.py \
  --config config/mlp_two_layer_diagnostic.json \
  --prior-run outputs/phase2/depth_diagnostic/run.json \
  --output-dir outputs/phase2/two_layer_diagnostic
```

`Network` and the training configuration now also accept `player_hidden_layers`, defaulting to two to preserve existing checkpoint structure. Values must be positive integers. The diagnostic runner supports one through three predeclared treatments per run, retaining unique-name, configuration-count, and shared compute checks.
