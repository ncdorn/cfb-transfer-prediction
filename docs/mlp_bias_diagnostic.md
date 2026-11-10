# MLP capacity and training-duration diagnostic

Run October 20, 2026 after reviewing the [Phase 2 baseline](phase2_baselines.md). The original one-season destination-aware MLP has training/development normalized yards MAE of **0.6221 / 0.6382**. A small gap alone does not establish high bias: early stopping can keep that gap small, and achievable prediction error with these inputs is unknown.

## Predeclared experiment

[`config/mlp_bias_diagnostic.json`](../config/mlp_bias_diagnostic.json) specifies three treatments, evaluated on both existing development folds and seeds 0/1/2:

1. Keep width 32 and weight decay 0.01; train for 200 epochs.
2. Keep width 32; remove weight decay and train for 200 epochs.
3. Increase width to 128; remove weight decay and train for 200 epochs.

The original learning rate 0.001, architecture depth, input fields, fold-local preprocessing, masked Huber objective, batch size 64, and evaluation scales stay fixed. Comparisons 1→2 and 2→3 respectively isolate weight decay and width at the same training horizon. Baseline→1 changes the training duration. The original baseline uses chronological internal validation to select duration; these diagnostic treatments use a fixed, predeclared 200-epoch horizon. They do not select epochs from outer development scores and do not automatically replace the original baseline.

This diagnostic expands the original three-configuration limit to **six configurations for the one-season destination-aware MLP only**. The Phase 1 dataset and original Phase 2 configuration/results remain unchanged. The 100,000-parameter, 200-transfer-epoch, and shared 12-hour development ceilings remain in force. The largest diagnostic network has **53,768 parameters**. A fresh five-epoch pilot benchmarks that width before running the diagnostic. Training uses one CPU thread and no new dependencies. The run took 12.05 seconds; the original baseline run plus this diagnostic consumed 0.0126 CPU device-hours. Repeat runs must also be accounted for against the shared budget.

## Results

Scores use the same position-balanced normalized yards MAE on both training and development rows, sharing each fold's transfer-training scales. Values average seeds first and the two years equally. Lower is better.

| Treatment | Training | Development | Dev minus original |
| --- | ---: | ---: | ---: |
| Original MLP with internal duration selection | 0.6221 | **0.6382** | — |
| Width 32, weight decay 0.01, 200 epochs | 0.4698 | 0.6958 | +0.0576 |
| Width 32, no weight decay, 200 epochs | 0.4654 | 0.7002 | +0.0621 |
| Width 128, no weight decay, 200 epochs | **0.2238** | 0.8687 | +0.2305 |

| Treatment | 2023 train / dev | 2024 train / dev |
| --- | --- | --- |
| Original | 0.6062 / 0.6267 | 0.6379 / 0.6497 |
| Longer training | 0.4523 / 0.6706 | 0.4874 / 0.7209 |
| No weight decay | 0.4500 / 0.6740 | 0.4808 / 0.7265 |
| Wider network | 0.2008 / 0.8075 | 0.2468 / 0.9299 |

The treatments substantially improve training fit while worsening development performance in both years. These outcomes show that capacity and training duration can reduce in-sample error, but the extra fit does not generalize here. They do not support increasing capacity, extending training, or removing regularization as an immediate forecast improvement. The original small train/dev gap was not sufficient evidence that high bias was the main limitation.

Paired athlete-bootstrap 95% percentile intervals for development-score differences versus the original baseline are +0.0370 to +0.0798 for longer training, +0.0407 to +0.0850 without weight decay, and +0.1883 to +0.2766 for greater width. The 1,000 resamples preserve athlete clusters across years, fixed scales, and equal position/year weighting. These conditional development intervals exclude original model-selection uncertainty and repeated-experiment effects.

Retain the original MLP baseline. Future experiments can test whether additional pretraining data and better verified predictor information improve generalization; these results do not establish that either will help. Keep the required scratch/pretrained architecture comparisons matched. **2025 remains unevaluated.**

## Reproduce and inspect

With the existing Phase 1 dataset and Phase 2 baseline outputs:

```sh
LOKY_MAX_CPU_COUNT=1 .venv/bin/python scripts/diagnose_mlp_bias.py
LOKY_MAX_CPU_COUNT=1 .venv/bin/python -m unittest discover -s tests -v
```

For repeat runs, select a new `--output-dir`; the runner refuses to overwrite an existing run. `--baseline-dir`, `--dataset-dir`, and `--config` accept alternate paths. The runner checks dataset/checkpoint hashes, refits the same preprocessing, verifies it matches the saved baseline, and reproduces the baseline development scores before comparing treatments. It writes checkpoints and predictions under ignored `outputs/phase2/bias_diagnostic/`, with all train/dev metrics, training-loss curves, hashes, parameter/step counts, the pilot, timing, and paired comparisons in `run.json`. The test suite exercises a complete synthetic diagnostic, baseline preservation, checkpoint predictions, and output protection. No API requests or new data are used.
