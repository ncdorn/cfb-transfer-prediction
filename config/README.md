# Experiment configurations

The current planned benchmark is [`regular_season_rates.json`](regular_season_rates.json), described in the [regular-season rate plan](../docs/regular_season_rate_plan.md). It is a **planning contract, not an executable training configuration**. Existing scripts do not consume it. The [offline R1 inventory](../docs/regular_season_participation.md) and [R1 participation labels](../docs/regular_season_participation_labels.md) are built (sources: `participation_sources.json`; frozen acceptance rules and dated pre-model revisions: `participation_acceptance.json`); the [fold/position support check](../docs/regular_season_rate_support.md) passes. The three R1 gates (source review/game classification, acceptance rules frozen before model errors, participation audit) passed November 10, 2026; a rate dataset builder and compatible model/pretraining runners remain pending, and the R2–R5 gates remain false. Do not pass it to the existing full-season diagnostic.

| Configuration | Scope | Status |
| --- | --- | --- |
| `phase1.json` | Original regular-season totals dataset, temporal folds, compute ceilings | Historical frozen contract |
| `phase2.json`, `phase3.json`, `phase4.json` | Original baseline, sequence, and pretraining comparisons | Completed totals experiments |
| `phase5.json` | Original robustness, human audit, final-test selection | Frozen totals reference; 2025 unevaluated |
| `phase4_*diagnostic.json`, `mlp_*.json` | Targeted totals follow-ups | Separate historical experiments |
| `player_exposure.json`, `player_exposure_source_review.json` | Prior full-season GP/rate features and adjudicated source conflicts | Completed feature experiment; regular-season totals targets |
| `rate_outputs.json` | Direct full-season rates versus full-season totals plus GP | Completed exploratory diagnostic; includes postseason |
| `participation_sources.json`, `participation_acceptance.json` | Official participation sources and R1 label acceptance/validation rules | Frozen for labels-v1 |
| `regular_season_rates.json` | Reliable regular-season appearances, rate model/pretraining reruns, then original forecast comparison | Planned; data audit first |

Keep historical configurations and output directories intact. New dataset/run manifests must record configuration, source, input, fold and checkpoint hashes. Freeze coverage rules and source adjudication before looking at candidate errors. Unknown participation is not a zero label. A reported GP field must have an audited regular-season horizon; neither stat-bearing game counts nor full-season GP may silently replace it.

The new neural objective weights standardized count/game and yards/game equally (0.5 each), with GP auxiliary (0.1). Selection and early stopping use only the equal-position, equal-target normalized rate MAE. GP uses `log1p` so independently verified zero appearances can be supervised; inverse predictions are bounded to the audited season horizon. This changes the exploratory full-season experiment's positive-GP `log` target and requires new checkpoints. A zero GP prediction does not define a rate conversion: freeze and validate the original-forecast conversion policy before comparison, without substituting realized GP or an arbitrary epsilon.

Executable rate configs will declare ordered search candidates, matched scratch/pretrained budgets, preprocessing, nested duration selection, GP prediction/conversion policy, and source/coverage thresholds at R2. Reuse the original three-candidate MLP/GRU grids as the initial search scope, freezing any changes before training. The original totals winner is a reference, not an assumed rate winner. Carry cumulative compute from `outputs/rate_outputs/development/run.json` (or the latest subsequent run); the ceilings in `phase1.json` still apply. Run a pilot and revise the documented scope before exceeding them.
