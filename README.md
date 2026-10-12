# College Football Transfer Fit

CS230 research project to predict a transfer player's first-season opportunity and production at a destination. The project tests destination context, same-school next-season pretraining followed by transfer fine-tuning, and sequence modeling of player histories. Pretraining and season-level sequences are required contributions; destination-roster attention is future work. See the [working outline](docs/cfb_transfer_fit_outline_draft.md) for the prediction task, experiments, and research safeguards.

## Start here

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and Python 3.12.
2. Run `uv sync` in this directory.
3. Request a [CFBD API key](https://api.collegefootballdata.com/getting-started) before the data audit. Store it outside the repository and expose it as `CFBD_API_KEY` in your shell.

Collaborators and coding agents should follow the [CFBD API guide](docs/cfbd_api_guide.md) for authentication, cache reuse, request budgeting, and the full audit workflow from a fresh clone.

The [Phase 0 CFBD audit](docs/phase0_data_audit.md) has a first live probe and reproducible script. No modeling pipeline or model has been implemented yet. Dependencies will be added as the data audit and model requirements become concrete.

## First milestone

Audit recent completed FBS-to-FBS transfers and the available first-season labels. Document player linkage, target coverage, and which features were available at the prediction cutoff. Freeze positions, labels, and the cutoff from that evidence. Review the [2014–2024 same-school audit](docs/same_school_data_audit.md), finish transfer-specific history-depth and historical identity/position checks, then freeze the data before training MLP/GRU scratch-versus-pretrained comparisons.

Keep source records with retrieval metadata. Do not commit API keys, raw data, derived datasets, model checkpoints, or generated outputs.
