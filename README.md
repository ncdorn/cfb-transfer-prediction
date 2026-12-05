# College Football Transfer Fit

CS230 project forecasting a college football transfer player's first-season regular-season count/game and yards/game. The final comparison uses pretrained GRUs, boosted trees, and persistence. Start below to run the code; [experiment details](docs/regular_season_rate_stage6_evaluation.md) describe the research and results.

## 1. Install and run the tests

Use Python **3.12.5** and [uv](https://docs.astral.sh/uv/getting-started/installation/). The frozen experiment checks the exact Python and package versions; a different Python 3.12 patch version will fail verification.

```sh
git clone --branch v0.1.0 https://github.com/ncdorn/cfb-transfer-prediction.git
cd cfb-transfer-prediction
uv python install 3.12.5
uv sync --locked --python 3.12.5
LOKY_MAX_CPU_COUNT=1 uv run --locked python -m unittest discover -s tests
```

The tests use synthetic fixtures and need no data download, CFBD API key, or GPU. The locked model environment was checked on macOS with CPU execution; Linux and Windows have not been independently verified. An existing historical reader can emit a non-failing `ResourceWarning`.

## 2. Reproduce the final results

**A GitHub checkout alone does not contain the research data or checkpoints.** Download these two files from the [v0.1.0 release](https://github.com/ncdorn/cfb-transfer-prediction/releases/tag/v0.1.0):

This repository is private. Teaching staff need repository access and must sign in to GitHub to clone the code or download the release files; otherwise GitHub returns 404.

- [cfb-reproduction-v0.1.0.tar.gz](https://github.com/ncdorn/cfb-transfer-prediction/releases/download/v0.1.0/cfb-reproduction-v0.1.0.tar.gz)
- [cfb-reproduction-v0.1.0.tar.gz.sha256](https://github.com/ncdorn/cfb-transfer-prediction/releases/download/v0.1.0/cfb-reproduction-v0.1.0.tar.gz.sha256)

The release bundle contains frozen processed inputs, checkpoints, predictions, result reports, and the evidence needed to verify them. It excludes the final manuscript, credentials, and unrelated experiment outputs. No API key or network data collection is needed after installation and download.

Copy the two files into `outputs/reproduction/`, then run these commands from the repository root (macOS/Linux shell):

```sh
(cd outputs/reproduction && shasum -a 256 -c cfb-reproduction-v0.1.0.tar.gz.sha256)
tar -xzf outputs/reproduction/cfb-reproduction-v0.1.0.tar.gz -C .
LOKY_MAX_CPU_COUNT=1 uv run --locked python scripts/run_rates_final_v2.py check
LOKY_MAX_CPU_COUNT=1 uv run --locked python scripts/reproduce_release.py
```

The last command reloads checkpoints, reproduces every prediction, and compares the complete development and test reports exactly. It also verifies artifact hashes and audit evidence, including portable mappings for historical absolute paths. It fails if anything differs and does not modify the original runs or evaluation markers.

Expected output includes:

```text
2024: 4131 predictions and complete report match exactly
2025: 5328 predictions and complete report match exactly
```

The printed 2025 scores round to:

| Model | Normalized rate MAE (lower is better) |
| --- | ---: |
| Player-only pretrained GRU (primary) | 0.7000 |
| Player-only boosted tree (secondary) | 0.7104 |
| Destination-context pretrained GRU | 0.6968 |
| Destination-context boosted tree | 0.7057 |
| Persistence | 0.8470 |

All models use the same 432 audited positive-GP rate pairs from 592 candidates. The declared paired confidence intervals include zero. Scores average seed-specific errors, not ensemble predictions.

## 3. Retrain or inspect the pipeline

See the [running and reproduction guide](docs/reproduction.md) for fresh training, expected artifacts, troubleshooting, and packaging/sharing the bundle. Reproducing saved results above is distinct from retraining; do not overwrite archived experiment directories or rerun the original once-only `evaluate` command.

For collecting data from scratch, follow the [CFBD API guide](docs/cfbd_api_guide.md). This needs your own API key, request budgeting, and official participation audits. Live sources can change and are not a substitute for the frozen bundle when checking the submitted results.

## Research documentation

- [Final frozen model contract](docs/regular_season_rate_final_evaluation_v2.md), [sealed predictions](docs/regular_season_rate_stage5_predictions.md), and [final evaluation](docs/regular_season_rate_stage6_evaluation.md).
- [Rate experiment plan](docs/regular_season_rate_plan.md), [configuration index](config/README.md), and [report figure tooling](docs/final_report_figures.md).
- Historical totals experiments: [Phase 1 dataset](docs/phase1_dataset.md), [Phase 2 baselines](docs/phase2_baselines.md), [Phase 3 GRUs](docs/phase3_sequence.md), [Phase 4 pretraining](docs/phase4_pretraining.md), and [Phase 5 robustness](docs/phase5_robustness.md). These are earlier experiments, not the final regular-season rate benchmark.

Keep API keys, raw/processed data, checkpoints, generated outputs, and the local final report out of Git.
