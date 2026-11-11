# College Football Transfer Fit

CS230 research project to predict a transfer player's first-season opportunity and production at a destination. The project tests destination context, same-school next-season pretraining followed by transfer fine-tuning, and sequence modeling of player histories. Pretraining and season-level sequences are required contributions; destination-roster attention is future work. See the [working outline](docs/cfb_transfer_fit_outline_draft.md) for the prediction task, experiments, and research safeguards.

## Start here

**Current priority:** follow the [regular-season rate plan](docs/regular_season_rate_plan.md): first build and audit reliable regular-season appearances, then rerun the model and same-school pretraining comparisons on count/game and yards/game with auxiliary GP, then compare with the original regular-season forecasts. See the [configuration guide](config/README.md) and [planning contract](config/regular_season_rates.json). The [offline R1 inventory](docs/regular_season_participation.md) and [R1 official participation labels](docs/regular_season_participation_labels.md) are built and validated; the R2 fold/position support check, rate dataset and model runners remain pending. Preserve original results; 2025 stays reserved until the revised final-test freeze.

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and Python 3.12.
2. Run `uv sync` in this directory.
3. Request a [CFBD API key](https://api.collegefootballdata.com/getting-started) before the data audit. Store it outside the repository and expose it as `CFBD_API_KEY` in your shell.

Collaborators and coding agents should follow the [CFBD API guide](docs/cfbd_api_guide.md) for authentication, cache reuse, request budgeting, and the full audit workflow from a fresh clone.

The [Phase 0 CFBD audit](docs/phase0_data_audit.md) and same-school coverage audit are implemented. The [Phase 1 dataset contract](docs/phase1_dataset.md) defines a conservative retrospective dataset with shared flat/sequence inputs, provenance, and rolling folds. [Phase 2 baselines](docs/phase2_baselines.md) are trained on the 2023/2024 development folds: persistence, ridge regression, boosted trees, and player-only/destination-aware MLPs with one/three history seasons. [Phase 3 scratch GRUs](docs/phase3_sequence.md) add sequence-versus-MLP comparisons, a destination ablation, and an order diagnostic. [Phase 4](docs/phase4_pretraining.md) implements same-school pretraining and transfer fine-tuning for both matched-history encoders. [Phase 5](docs/phase5_robustness.md) completes robustness checks, audits human projections, and freezes the final comparison. The 2025 test remains unevaluated.

## Reproduce the original totals dataset and baselines

Reproduce the offline Phase 1 dataset from the populated cache:

```sh
uv sync --locked
.venv/bin/python scripts/build_phase1_dataset.py
LOKY_MAX_CPU_COUNT=1 .venv/bin/python -m unittest discover -s tests -v
LOKY_MAX_CPU_COUNT=1 .venv/bin/python scripts/run_phase2.py pilot --output-dir outputs/phase2/pilot
LOKY_MAX_CPU_COUNT=1 .venv/bin/python scripts/run_phase2.py development --output-dir outputs/phase2/development
.venv/bin/python scripts/summarize_phase2.py
```

Use new output directories for repeat training runs; see the Phase 2 instructions for `--pilot` and `--run-dir`. The first version retains 1,799 transfers and 17,860 same-school examples after conservative identity exclusions. Historical position timing and destination knowledge remain unverified; see the contract for limits. The original Phase 2 development winner scores 0.6382 versus persistence's 0.7168 and a post hoc constant position median's 0.6978; an exploratory one-season MLP regularization diagnostic reached 0.6376. The original Phase 3/4 comparisons did not improve that result. Sequential [Phase 4 optimizer follow-ups](docs/phase4_finetuning_diagnostic.md) reach **0.6256 with a scratch player-only GRU**, versus 0.6305 for the best pretrained GRU. [Phase 5](docs/phase5_robustness.md) freezes that development choice but finds the initialization ranking reverses under athlete purging (scratch 0.6601, pretrained 0.6318). The verified human benchmark covers only one 2024 quarterback and supports no general comparison. The 2025 test remains unevaluated.

Follow the [Phase 3 reproduction instructions](docs/phase3_sequence.md#reproduce) to pilot/train the scratch GRUs, then the [Phase 4 instructions](docs/phase4_pretraining.md#reproduce) to pretrain/fine-tune both encoders and verify checkpoint lineage. Their required `--prior-run` argument carries forward compute from the latest development run. The [Phase 5 commands](docs/phase5_robustness.md#reproduce) verify the original robustness artifacts and historical frozen contract without evaluating 2025. Complete R1–R5 of the revised plan before final testing.

The subsequent [games-played experiment](docs/player_exposure.md) adds audited prior full-season appearances and matching per-game production rates. Across five controlled variants, it does not improve development performance: games plus rates score 0.6295 versus the original GRU's 0.6256. All 61 tests pass and 30 new checkpoints reproduce predictions exactly. The 2025 test remains unevaluated.

A separate [rate-output experiment](docs/rate_outputs.md) directly predicts count/game and yards/game, with games played as an auxiliary output. On matching full-season labels, it improves the rate score to **0.6666** versus **0.7489** for a matched totals-plus-games GRU and **0.7714** for persistence. These rate scores are distinct from the original totals benchmark. All 65 tests pass; all 12 new checkpoints reproduce predictions. Reported-games MAE remains about 3.2 games on the observed-participation subset, and 2025 remains excluded.

Keep source records with retrieval metadata. Do not commit API keys, raw data, derived datasets, model checkpoints, or generated outputs.
