# Running and reproducing the submitted code

Start with the [README](../README.md): install Python 3.12.5, sync the lockfile, run tests, obtain the separate artifact bundle, and run `scripts/reproduce_release.py`. Run all commands from the repository root. The final report/manuscript is not part of this code handoff.

## What each command verifies

| Command | Inputs | Behavior |
| --- | --- | --- |
| `uv run --locked python -m unittest discover -s tests` | Git checkout only | Tests model, identity, masking, audit, and evaluation safeguards on synthetic fixtures |
| `uv run --locked python scripts/run_rates_final_v2.py check` | Extracted bundle | Checks frozen input hashes, exact environment, duration evidence, and corpus counts; does not train or score |
| `uv run --locked python scripts/reproduce_release.py` | Extracted bundle | Verifies bundle/audit hashes, reloads saved checkpoints, checks prediction equality, and recomputes both saved reports without writing to original runs |
| `uv run --locked python scripts/run_rates_final_v2.py rehearse --output-dir outputs/reproduction/retrained-2024` | Extracted bundle | Trains the frozen recipe on pre-2024 data and evaluates the 2024 development fold in a new directory |

Prefix model commands with `LOKY_MAX_CPU_COUNT=1` in a macOS/Linux shell. The runners also limit PyTorch and numerical-library threads to one. A GPU is not required. Tests and checkpoint reproduction were validated on macOS CPU; exact results on other operating systems have not been established.

## Where the artifacts go

Extract the supplied archive into the repository root. It preserves the relative paths referenced by the frozen configs:

- `data/processed/regular_season_rates/rates-v2/`: training inputs, development labels, masked reserved inputs, and dataset manifest.
- `data/processed/regular_season_rates/reserved-history-v3/`: audited historical-input overlay.
- `data/processed/regular_season_participation/outcomes-2025-v1/` and the required `data/raw/regular_season_participation/` evidence: accepted held-out labels and audit evidence.
- Required files under `outputs/regular_season_rates/` and `outputs/phase5/`: frozen selection/duration lineage, development rehearsal, final checkpoints, sealed predictions, and reports.
- `outputs/reproduction/manifest.json`: SHA256 values for every bundled file and portable mappings for historical audit paths.

The original outcome audit contains two absolute paths to auditing scripts. The manifest maps those references to the unchanged scripts in this checkout; their original expected hashes still apply. The frozen config, audit, and original run files are not rewritten.

A missing file or wrong hash is an error. Fresh API downloads will not necessarily match the archived snapshots. Do not edit frozen hashes or replace missing labels with zero to make verification pass.

## Fresh training

After the README checks succeed, run a new 2024 development rehearsal:

```sh
LOKY_MAX_CPU_COUNT=1 uv run --locked python scripts/run_rates_final_v2.py rehearse \
  --output-dir outputs/reproduction/retrained-2024
LOKY_MAX_CPU_COUNT=1 uv run --locked python scripts/run_rates_final_v2.py verify \
  --output-dir outputs/reproduction/retrained-2024
```

Use an output directory that does not already exist. The runner uses the frozen settings and durations with no new hyperparameter search. It records training time and carries forward the original development budget. A retry requires a different directory and `--prior-run` pointing to the preceding attempt's `run.json`; do not reset the compute ledger. The verifier creates `verification.json` exclusively, so run it once per newly trained directory.

Optional final refitting, without opening 2025 outcomes:

```sh
LOKY_MAX_CPU_COUNT=1 uv run --locked python scripts/run_rates_final_v2.py refit \
  --release-test-seal --output-dir outputs/reproduction/refitted-2025
```

This trains on transfer outcomes through 2024 and same-school outcomes through 2024, then writes masked-input 2025 predictions and a seal in the new directory. It does not score 2025. The explicit flag acknowledges final input inference; it does not authorize tuning against test errors. Use the saved-results verifier for the submitted 2025 scores. Do not delete `evaluation_started.json` or call `evaluate` on the archived final run: its one-time scoring guard is intentional.

## Preparing the teaching-staff handoff

From the author's populated workspace, build the bundle with the standard-library packager:

```sh
uv run --locked python scripts/package_reproduction_artifacts.py \
  --output outputs/reproduction/cfb-reproduction-v0.1.0.tar.gz
```

The packager checks frozen input/checkpoint/evidence hashes, includes only the required untracked data/output files, and writes a `.sha256` checksum alongside the archive. It refuses to overwrite either file. It excludes `final_report/`, API credentials, environments, and unrelated cached data. Use a new filename if rebuilding an existing archive.

The archive and checksum are attached to the [v0.1.0 GitHub release](https://github.com/ncdorn/cfb-transfer-prediction/releases/tag/v0.1.0), with direct download links in the README. Share that release link in the course submission so teaching staff can obtain the code and both files in one place. Data and checkpoints remain outside the Git source tree.

The repository is private. Give teaching staff repository access before submitting the link, and have them sign in when downloading. A release link alone does not grant access; unauthenticated requests return 404.

Before handing it over, extract the archive into a fresh checkout, install with `uv sync --locked --python 3.12.5`, and run the README commands. Checkpoint/report reproduction is a separate check from training again from scratch. Do not claim full retraining has been verified unless that run and its verifier have completed.

## Verified handoff

On December 4, 2026, a separate GitHub checkout on macOS CPU was populated only by extracting the prepared bundle. The locked installation and all 234 tests passed. The read-only verifier reproduced all 4,131 development and 5,328 final prediction records and both complete reports exactly, including audit evidence hashes. A fresh 2024 training run and its verifier passed and matched the archived predictions/report exactly. A fresh final refit also matched all 5,328 archived predictions; no new 2025 scoring was run. Original archived artifacts were unchanged. Other platforms have not been independently tested.

## Troubleshooting

- **Missing artifact manifest or dataset:** obtain and extract the separate archive into the repository root. A Git clone contains neither `data/processed/` nor archived outputs.
- **Environment differs from frozen environment:** use `uv sync --locked --python 3.12.5`; do not upgrade packages or regenerate the lockfile. The exact versions are Python 3.12.5, NumPy 2.5.4, PyTorch 2.14.1, and scikit-learn 1.9.1.
- **Artifact or checkpoint hash mismatch:** stop and obtain the matching bundle/code release. Do not bypass verification.
- **Existing output directory or verification file:** choose a new training directory and preserve prior attempts; saved-results verification itself is read-only and repeatable.
- **Missing CFBD key:** tests and the bundled reproduction path do not need one. Only the separate [live data collection workflow](cfbd_api_guide.md) requires credentials and network retrieval.
