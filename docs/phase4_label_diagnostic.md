# Phase 4 zero-production label diagnostic

This third follow-up investigates the label-distribution mismatch after completing the two [optimizer experiments](phase4_finetuning_diagnostic.md). It evaluates already-saved development predictions; it trains no model and changes no target or eligibility rule.

A verified zero-production pair has observed count and yard masks and exactly `[0, 0]` targets. Missing or partial labels are never zeros. Report coverage for the same-school pretraining corpus, transfer-training corpus, and held-out transfers within each development fold.

For each architecture/context combination under original, slower-encoder, and stronger-decay optimization, compare selected pretrained and scratch predictions on the same held-out rows. Report raw count/yard errors by position, year, seed, and label group. Decompose the primary score difference into verified-zero and other-labeled contributions while retaining the full position/year denominators. The two contributions sum to the overall score difference; they are not conditional subgroup scores. Athlete-bootstrap intervals resample the original full cohort, retaining the original evaluation scales and equal position/year weighting.

The analysis is descriptive and conditional on the already selected models. It cannot establish whether label selection causes pretraining gains or losses. Adding same-school zeros would require verified outcome evidence and a new dataset version with matched retraining. The frozen dataset's unknown labels remain unknown. 2025 remains excluded.

```sh
LOKY_MAX_CPU_COUNT=1 .venv/bin/python -m unittest discover -s tests -p test_phase4_labels.py -v
.venv/bin/python scripts/diagnose_phase4_labels.py \
  --prior-run outputs/phase4/regularization_diagnostic/run.json \
  --output-dir outputs/phase4/label_diagnostic
```

Use the working environment described in [Phase 4](phase4_pretraining.md#reproduce). A new output directory preserves previous analyses. Generated `analysis.json` contains source hashes, coverage, all position/target slices, paired differences and intervals, and cumulative development compute; `summary.md` shows the score decomposition.

## Results

The coverage mismatch is confirmed:

| Development fold | Same-school pairs / verified zeros | Transfer-training pairs / verified zeros | Held-out pairs / verified zeros |
| --- | --- | --- | --- |
| 2023 | 14,969 / 0 (0%) | 406 / 52 (12.81%) | 342 / 51 (14.91%) |
| 2024 | 16,461 / 0 (0%) | 748 / 103 (13.77%) | 459 / 69 (15.03%) |

The same-school corpus is selected for observed complete target pairs; no missing-target reconciliation was added for it. These results do not mean the underlying same-school population had no zero-production outcomes. The transfer corpus includes zeros verified by the Phase 1 reconciliation rules.

The error decomposition does **not** show zero-production cases dominating the GRU's negative-transfer point estimates:

| Selected pretrained minus scratch | Overall score difference | Verified-zero contribution | Other-label contribution |
| --- | ---: | ---: | ---: |
| Original player-only GRU | +0.0056 | +0.0010 | +0.0046 |
| Original destination-aware GRU | +0.0050 | -0.0003 | +0.0053 |
| Slower player-only GRU | +0.0045 | +0.0006 | +0.0039 |
| Slower destination-aware GRU | +0.0059 | +0.0012 | +0.0047 |
| Stronger-decay player-only GRU | +0.0055 | +0.0008 | +0.0047 |
| Stronger-decay destination-aware GRU | +0.0058 | +0.0004 | +0.0054 |

For the stronger-decay player-only GRU, the zero contribution's interval is [-0.0005, +0.0022], and the other-label contribution's interval is [-0.0014, +0.0111]. Both include zero. Original destination-aware pretraining actually reduces the zero group's point-estimate error while worsening the total. Most excess GRU error occurs among other labeled pairs under every tested optimizer, so the coverage mismatch alone is insufficient evidence for its cause.

For stronger-decay player-only MLPs, pretraining improves the selected score by -0.0081, comprising -0.0023 on verified-zero contributions and -0.0058 on other labels. The architecture-dependent pattern further cautions against treating missing pretraining zeros as the sole explanation. All twelve comparisons, uncertainty intervals, raw position/target errors, and seeds are saved.

No data revision or fabricated zero label is warranted by this analysis alone. A future completeness audit could reconcile unknown same-school targets using verified game evidence, but it would require a new dataset version and matched retraining before any claim of improved pretraining. The current data contract remains frozen. After this analysis, cumulative recorded development consumption is **0.24472 CPU hours**; 2025 remains unevaluated.
