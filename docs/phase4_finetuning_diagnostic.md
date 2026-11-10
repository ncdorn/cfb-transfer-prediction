# Phase 4 slower-encoder fine-tuning diagnostic

Predeclared November 9, 2026 after the original [Phase 4 results](phase4_pretraining.md). This is the first follow-up: test whether updating pretrained player representations more gently improves transfer forecasts. Stronger regularization and the zero-production label mismatch remain separate follow-ups.

## Frozen comparison

The only new optimizer choice is an encoder learning-rate multiplier of **0.1**. Player-encoder weights, the GRU position encoder, and the learned missing-history representation receive this rate. Fresh destination/fusion/output layers retain the original configuration's learning rate. Thus the original 0.001/0.0003 rates become 0.0001/0.00003 for player parameters. Every parameter remains trainable; there is no warm-up, freezing schedule, or weight-decay change.

Run the three original configurations for both MLP and GRU, both context variants, both scratch and pretrained initialization, seeds 0/1/2, and the 2023/2024 development folds. Applying the same split learning rates to scratch controls keeps the initialization comparisons matched. The original uniform-rate results are verified and reused. Original pretraining checkpoints are reused at their exact internal/outer temporal boundaries; no additional pretraining is performed.

The new experiment adds **144 outer transfer fits and 144 internal duration-selection fits**. It explicitly expands the targeted three-season transfer configuration cap from **three to six per architecture/initialization/context variant**. Pretraining configurations/checkpoints, data, masks, chronological splits, preprocessing, parameter caps, batch size, the 200-epoch transfer ceiling, patience 20, and seeds remain fixed. All work shares the existing 12-hour development limit and cumulative 0.5-hour pilot allowance. The frozen dataset and original result files are preserved.

Select configurations within each three-setting optimizer treatment using the existing seed-averaged, position/year-balanced normalized yards MAE, with ordered ties. Report slower-minus-uniform differences for each initialization, pretrained-minus-scratch differences under slower updates, and fixed-configuration differences. The 1,000 athlete bootstrap draws preserve fixed scales and equal position/year weighting. Intervals exclude selection and repeated-tuning uncertainty. This is an exploratory follow-up after inspecting development results, with no automatic promotion or 2025 evaluation.

## Reproduce

Use the temporary locked environment described in the [Phase 4 instructions](phase4_pretraining.md#reproduce), or a working project environment:

```sh
LOKY_MAX_CPU_COUNT=1 .venv/bin/python -m unittest discover -s tests -p test_phase4_finetuning.py -v
LOKY_MAX_CPU_COUNT=1 .venv/bin/python scripts/diagnose_phase4_finetuning.py run \
  --prior-run outputs/phase4/development/run.json \
  --output-dir outputs/phase4/finetuning_diagnostic
.venv/bin/python scripts/diagnose_phase4_finetuning.py verify \
  --output-dir outputs/phase4/finetuning_diagnostic
```

Use a new output directory for repeats and carry the latest cumulative compute report through `--prior-run`. Configuration is [`config/phase4_finetuning_diagnostic.json`](../config/phase4_finetuning_diagnostic.json). Existing Phase 2, Phase 3, and Phase 4 artifacts must be present. All training is offline with unchanged dependencies.

The runner first verifies original Phase 4 corpora/checkpoints without rewriting their reports, then measures the two architectures and initialization modes with internal chronological validation. It records effective parameter-group learning rates, internal/outer pretraining hashes, preprocessing, curves, errors, paired comparisons, and cumulative compute. New output files include `run.json`, `predictions.jsonl`, `checkpoints/`, `summary.md`, `diagnostics.json`, and `verification.json`. Corpus IDs remain in the original Phase 4 manifests instead of being duplicated in this diagnostic.

## First follow-up results

All 144 new checkpoints reproduce their saved predictions and metrics exactly. Slower updates improve several development scores, including scratch models. The selected equal-year scores are:

| Architecture / context | Original scratch | Slower scratch | Original pretrained | Slower pretrained |
| --- | ---: | ---: | ---: | ---: |
| MLP, player-only | 0.6536 | 0.6447 | 0.6523 | 0.6363 |
| MLP, destination-aware | 0.6472 | 0.6456 | 0.6533 | 0.6405 |
| GRU, player-only | 0.6382 | **0.6260** | 0.6438 | 0.6305 |
| GRU, destination-aware | 0.6394 | 0.6332 | 0.6444 | 0.6391 |

The scratch player-only GRU is the new development leader. Its slower-minus-original difference is -0.0122, with athlete-bootstrap interval [-0.0215, -0.0029]. The improvement therefore cannot be attributed specifically to preserving pretrained representations. Under the same slower optimizer, pretrained-minus-scratch differences are -0.0084 for player-only MLP (interval [-0.0161, -0.0001]) and +0.0045 for player-only GRU ([-0.0020, +0.0113]). Pretraining benefits are architecture-dependent and remain exploratory.

The original frozen benchmark's best score was 0.638170. A prior exploratory one-season MLP regularization experiment reached 0.637602; both are above the new scratch GRU point estimate. No final-test configuration is automatically promoted. The original diagnostic runner used for this first execution is archived with the ignored run artifacts before extending it for the next experiment.

## Second follow-up: stronger transfer regularization

Predeclared after completing and verifying the first follow-up: increase transfer-stage AdamW weight decay from **0.01 to 0.1**, holding the encoder multiplier at **0.1**. Compare against the first follow-up's matched slower-encoder scratch/pretrained controls. Pretraining stays at its original weight decay and reuses exactly the same checkpoints. Thus only transfer weight decay changes in this sequential comparison.

[`config/phase4_regularization_diagnostic.json`](../config/phase4_regularization_diagnostic.json) adds three configurations per architecture/initialization/context variant, taking the targeted cumulative cap from six to nine. The same two folds, seeds, context ablations, inputs, masks, preprocessing, 200-epoch ceiling, patience, selection rule, and compute allowances apply. There are another 144 outer fits and 144 internal duration-selection fits. Results will not be used to retune the treatment mid-run, and 2025 remains excluded.

```sh
LOKY_MAX_CPU_COUNT=1 .venv/bin/python scripts/diagnose_phase4_finetuning.py run \
  --config config/phase4_regularization_diagnostic.json \
  --control-dir outputs/phase4/finetuning_diagnostic \
  --prior-run outputs/phase4/finetuning_diagnostic/run.json \
  --output-dir outputs/phase4/regularization_diagnostic
.venv/bin/python scripts/diagnose_phase4_finetuning.py verify \
  --control-dir outputs/phase4/finetuning_diagnostic \
  --output-dir outputs/phase4/regularization_diagnostic
```

## Second follow-up results and current candidate

All 144 stronger-decay checkpoints reproduce their saved predictions and metrics exactly. Selected equal-year scores are:

| Architecture / context | Slower scratch, decay 0.01 | Slower scratch, decay 0.1 | Slower pretrained, decay 0.01 | Slower pretrained, decay 0.1 |
| --- | ---: | ---: | ---: | ---: |
| MLP, player-only | 0.6447 | 0.6441 | 0.6363 | 0.6360 |
| MLP, destination-aware | 0.6456 | 0.6431 | 0.6405 | 0.6396 |
| GRU, player-only | 0.6260 | **0.6256** | 0.6305 | 0.6311 |
| GRU, destination-aware | 0.6332 | 0.6325 | 0.6391 | 0.6384 |

The largest selected weight-decay gain is for the scratch destination-aware MLP: -0.0024, interval [-0.0036, -0.0011]. The leading scratch player-only GRU improves by only -0.000433, interval [-0.0009, +0.0001]. That interval includes zero. Stronger decay slightly worsens the selected pretrained player-only GRU (+0.0006, interval [+0.0001, +0.0009]); it is not uniformly helpful.

The best development candidate is now the **scratch player-only three-season GRU**, hidden size **48**, player/position/missing-history learning rate **0.0001**, fusion/head learning rate **0.001**, and weight decay **0.1**. Its 2023/2024 scores are **0.613732 / 0.637420**, averaging **0.625576**. Seed-score standard deviations are 0.0039/0.0075. It has the original 11,240 parameters and no destination branch. The best pretrained GRU across the two follow-ups remains the weaker-decay player-only configuration at **0.630501**. The best pretrained MLP reaches **0.6360** with stronger decay.

The first follow-up consumed 98.60 seconds / 0.02739 development CPU hours; the second consumed 111.70 seconds / 0.03103 hours. Recorded cumulative development usage after both is **0.24370 hours**, with cumulative pilot usage **0.000798 hours**. Both pilots estimated development ceilings below 0.33 hours with a two-times margin. All **45 repository tests pass**, and all **288 new outer checkpoints** reproduce their predictions exactly. The tests also verify original source files and first-follow-up reports remain unchanged during the next run.

These sequential experiments improve the development candidates, but additional model selection has occurred on the same two seasons. Phase 5 must assess robustness and freeze choices before any 2025 evaluation. The [third follow-up](phase4_label_diagnostic.md) checks zero-label coverage and error contributions without changing labels or training another model.
