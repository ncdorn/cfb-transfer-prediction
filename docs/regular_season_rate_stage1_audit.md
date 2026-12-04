# Stage 1: regular-season rate experiment record

Audited December 2, 2026 for the [staged finalization plan](regular_season_rate_finalization.md). **Stage 1 reconciliation is complete, with an artifact-availability gap recorded below. R5 is not frozen and the 2025 test remains sealed.** No training, inference or model evaluation was run. Current checks read development metadata, opaque file hashes and the already-redacted rate dataset; they did not inspect sealed outcome values.

The detailed local audit is `outputs/regular_season_rates/finalization/stage1_2026_12_02/audit.json` (ignored). Historical datasets, configs, runs, predictions, checkpoints and verification records were not modified.

## Working baseline and data

The working baseline is **regular-season-rates-v2**, using **regular-season-participation-v3** and the original `retrospective-v1` fold membership. [rates-v1](regular_season_rate_development.md) remains the frozen historical rate reference; the [rates-v2 rerun](regular_season_rate_v2_rerun.md) is a post hoc label-coverage sensitivity check, not a pre-registered replacement experiment.

| Item | Pinned record |
| --- | --- |
| Dataset contract | [`config/regular_season_rates_dataset_v2.json`](../config/regular_season_rates_dataset_v2.json) |
| Development contract | [`config/regular_season_rates_dev_v2.json`](../config/regular_season_rates_dev_v2.json) |
| Dataset manifest | `data/processed/regular_season_rates/rates-v2/manifest.json` |
| Manifest SHA-256 | `c04e157cdb24423e4ecb201bbde1f08f58acadeffa3a2545136686e819354e67` |
| Dataset-config SHA-256 | `5a3a914bcf8d04cfa779abf11a39edaa687a380da394bdee42a55582d4a76909` |
| Accepted-label SHA-256 | `2103b2126218743527615714a1791c6a9a1276fac3624aae040b766833dbf214` |
| Redacted flat-data SHA-256 | `940467ec12342af62474db529e6cc8dd61b9db3497f3739bb9c8642c14d1930b` |

The manifest, source/flat/sequence output hashes, dataset contract and accepted-label bytes match the pinned hashes. The accepted-label check hashed bytes without inspecting label values. The dataset reserves outcome year 2025, its final held-out cohort is marked `reserved`, and all 592 reserved source rows have masked/null totals, GP and rates.

| Partition | Transfer rate pairs | Transfer GP labels | Same-school pretraining rate pairs |
| --- | ---: | ---: | ---: |
| 2023 training | 271 | 271 | 10,340 |
| 2023 held-out | 275 | 275 | — |
| 2024 training | 546 | 546 | 11,611 |
| 2024 held-out | 348 | 351 | — |
| Eventual final training, through 2024 | 894 | 897 | 12,774 |

The final training counts are already in the manifest; no final refit was performed. The 894 complete rate pairs represent a 63.7% increase over 546. There are three additional GP-supervised rows with verified GP=0 and undefined rates. The 592 reserved candidates are not a guaranteed rate-scoring sample.

Reserved-history GP coverage is **179/592, 320/592 and 314/592** at offsets −3, −2 and −1. These are permitted pre-2025 histories. The older rates-v1 table in the dataset doc reports 168/305/298; use the current rates-v2 manifest for Stage 2 inventory. Missing history must retain masks, not remove test rows.

The participation gates `validation_support_met` and `validation_agreement_met` pass. The two explicit waivers are `acceptance_rules_frozen_before_model_errors` and `statcrew_validation_met`. They are bound to the accepted-label hash above; StatCrew is disabled and supplies no accepted labels. A data revision requires newly recorded gates/waivers, not automatic reuse. See the [dataset contract and limits](regular_season_rate_dataset.md).

## Current primary and secondary candidates

These roles carry forward the existing [GRU tuning decision](regular_season_rate_gru_tuning.md); they do not freeze the eventual post-augmentation R5 choice. Lower S is better. Scores average seed errors, then the two development years.

| Role | Variant | Configuration/settings | 2023 | 2024 | S |
| --- | --- | --- | ---: | ---: | ---: |
| Primary candidate | `gru_pretrained_h3_player` | Tuning c8: width 48, LR 0.0003, encoder LR ×0.1, weight decay 0.1 | 0.7179 | 0.6776 | 0.6978 |
| Secondary candidate | `boosted_tree_h3_player` | R3 c2: 15 leaves, L2 10 | 0.7042 | 0.6936 | 0.6989 |

Both use three calendar history slots and player-only inputs. The GRU uses seeds 0/1/2, masked Huber target weights 0.5/0.5/0.1 for count/G, yards/G and auxiliary GP, and rate-only duration/model selection. Its tuned settings apply during fine-tuning: c8 reuses the **base c2** R3 pretraining recipe (width 48, LR 0.0003, weight decay 0.01), with fresh transfer heads and optimizer. Do not reuse the old R3 player-GRU selection's c0 encoder or apply the fine-tuning decay/multiplier to pretraining by accident. Current metadata checks confirm all pretrained tuning fits link to the right R3 base, year, stage and seed.

The margin is only 0.0011 S, the models split the development years, and the GRU had a larger search. No GRU-minus-tree paired interval was declared/computed in the tuning run. This is a near-tie; the tuning intervals concern tuned-minus-R3 GRUs. The later shuffled diagnostic does not promote or demote a model.

Saved GRU c8 transfer durations are 65/94/88 epochs in 2023 and 67/74/88 in 2024, in seed order 0/1/2. Tree c2 durations are 56 and 28 iterations in the respective years, identical across seeds. **These are development durations, not frozen final durations.** R5 must state its aggregation rule and pretraining durations explicitly.

## Experiment and candidate accounting

| Experiment | Scope tried | Selection status |
| --- | --- | --- |
| [Original totals Phases 1–5](phase5_robustness.md), including optimizer/capacity diagnostics | Historical totals grids and follow-ups; keep their own search records | Archived totals reference, not the rate-model choice |
| [Prior exposure features](player_exposure.md) and [full-season rate outputs](rate_outputs.md) | Separate feature/output experiments and full-season labels | Historical exploratory evidence; scores differ from this benchmark |
| [R3 rates-v1](regular_season_rate_development.md) and [rates-v2 rerun](regular_season_rate_v2_rerun.md) | Three ordered settings per learned variant, separately fitted on each dataset | rates-v2 supplies the current baseline; v1 preserved |
| R4 on v1 and v2 | Eight fixed matrix conditions with athlete purging, intervals, slices, order diagnostic and original-forecast comparisons | Robustness evidence; no new hyperparameter search |
| [GP weighting](regular_season_rate_gp_weighting.md), rates-v1 | Uniform, sqrt(G), G at fixed R3-selected settings across 18 rate variants | No weighting adopted |
| [Workload shares](regular_season_rate_usage.md), rates-v1/usage-v1 | Baseline and share arms at fixed settings across 18 rate variants | Not adopted; CFBD usage arm dropped before freeze |
| [Portal features](regular_season_rate_portal.md), v1 and v2 | Four fixed-setting arms across nine destination-aware variants per dataset; only departures-only eligible for adoption | Not adopted in either run |
| [GRU fine-tuning](regular_season_rate_gru_tuning.md), rates-v2 | Twelve settings per each of four GRU variants | Pretrained player c8 and destination c7 adopted; player c8 becomes champion |
| [Shuffled rate-GRU diagnostics](rate_gru_random_split_diagnostic.md) | Four fixed treatments on v1; six on tuned v2; three split seeds and three model seeds | Descriptive mixed-year evidence only; no selection change |
| Augmentation/further final tuning | Not run | Must freeze the proposed Stage 3 grid first |

Candidate counts must say **per variant**, rather than implying three total models per family. R3 has four ridge variants × three settings = 12 model/configuration combinations, four tree variants × three = 12, six rate-MLP variants × three = 18, and four rate-GRU variants × three = 12. Four matched neural totals-control variants add 12 combinations; persistence has no grid. Seeds/folds/refits are additional fits, not new candidate settings.

The expanded GRU grid has 12 settings × four variants = 48 combinations, including the original three settings per variant. It adds nine settings per variant, **not 12 more or a 15-setting union**. Its 288 outer fits include 72 exact R3-index refits. Rerunning on a revised label set is another use of development data, not independent confirmation. Fixed-setting weighting/share/portal arms and earlier totals diagnostics must remain visible in the report even though they are not part of the 12-setting GRU grid. The matched R3/R4 matrix remains the evidence for controlled architecture/pretraining claims.

## Verification evidence and current availability

Four saved November 11 verification records are hash-bound to the current development run files and, where recorded, reports:

| rates-v2 directory | Stored verification evidence |
| --- | --- |
| `development/` | 350 fits and 72 pretraining checkpoints; predictions, masks and scores reproduced |
| `r4/` | 48 purged fits and 36 purged pretraining checkpoints; report reproduced |
| `portal/` | 184 fits and 96 pretraining checkpoints; report reproduced |
| `gru_tuning/` | 288 fits; predictions, scores and report reproduced, with encoder linkage checked by the verifier |

These are **historical verification results**. The current audit made 603 successful hash comparisons, checked stored verification/run/report bindings, inventoried 1,180 checkpoint references across those four runs and the tuned shuffled diagnostic, and checked tuning-to-R3 encoder linkage from metadata. It did not reload models or regenerate predictions. All 28 discovered run manifests explicitly mark `test_2025_evaluated: false`.

**Availability gap:** the initial file-flag snapshot found 631 distinct referenced paths marked as macOS dataless cloud placeholders (635 references, including 619 checkpoint references and some scripts/config/prediction/pilot artifacts). Those references were explicitly recorded as unavailable and skipped for fresh byte verification. Five of the six primary c8 transfer checkpoints were placeholders at inspection. Availability can change as files hydrate; the ignored audit records the exact paths and expected hashes. This is not a hash mismatch, but it prevents a claim that every artifact has been freshly verified.

The tuned shuffled diagnostic has no separate `verification.json`; it is not covered by the four verification records above. Its available artifacts were hash-checked and its unavailable paths inventoried. Its saved results remain descriptive evidence.

The rates-v2 R3/R4/GRU verifiers pin script paths in `.claude/worktrees/athlete-stats-scraping-d36a97`; the worktree exists. Preserve that path and historical script bytes until the verifiers have been rerun successfully. Resolve unavailable artifacts and verify predictions before R5; fail if their bytes or lineage do not match. Do not train replacements or overwrite historical verification records to hide an availability problem.

## Compute ledger

The current development tip is `outputs/regular_season_rates/rates_v2/random_split_80_20_tuned/run.json`, SHA-256 `781c2bce3c225c360b81bef4ba08a676b55b3aa86b16b0bcedaf01222b735a11`. It is complete and no discovered run has greater cumulative development use. The following chain's predecessor hashes and cumulative-hour arithmetic match:

| Ledger order | Cumulative development hours |
| --- | ---: |
| GP-weighting source carried into rates-v2 `prior_ledger.json` | 0.662580 |
| rates-v2 R3 | 0.789878 |
| rates-v2 R4 | 0.835050 |
| Workload-share experiment (v1) | 0.917421 |
| Portal experiment (v1) | 1.048577 |
| Portal rerun (v2) | 1.166073 |
| GRU fine-tuning (v2) | 1.201657 |
| Tuned shuffled rate-GRU diagnostic (v2) | **1.318339** |

Remaining development allowance is **10.681661 of 12 CPU hours**. The latest recorded cumulative pilot use is **0.002998 of 0.5 hours**, from rates-v2 R3; later runs omit this field. Keep that pilot source separately instead of treating the missing tip field as zero. The **three-hour final budget remains reserved**. This metadata/hash audit adds no model-training run or device hours.

The bridge into v2 records separate GP-weighting and pilot sources. Its historical narrative omits the Phase 3 shuffled diagnostic, as already noted in the [rerun doc](regular_season_rate_v2_rerun.md); cumulative hours still include that run. The pilot source bytes were unavailable in the current snapshot, so its pinned hash is recorded without claiming a fresh comparison. Preserve the existing bridge rather than rewriting ledger history. Future training must chain from the current tip and include failed/retried compute.

## Next-stage requirements

- Stage 2: finish permitted input histories and any audited pretraining expansion. Keep outcome collection deferred while the user keeps 2025 sealed. A new dataset version must retain the current reference and record gates/waivers.
- Stage 3: freeze augmentation settings, training scope, adoption/tie rules and budget before fitting. Report negative results and cumulative searches.
- Before R5: make required artifacts locally available, rerun prediction/lineage verification, freeze durations and uncertainty, and implement/test the final runner on non-test data. Do not enable 2025 in the development runner.
- Reporting: keep rates as the sole primary endpoint and ×12 as a pace display. Retain participation-selection and retrospective timing limits; human comparisons remain restricted by their audit.
- Efficiency: boosted-tree seed fits are identical under the frozen deterministic settings, so two of three repeated seed fits add no information. A future final-run contract can specify one deterministic tree fit; preserve existing runs and neural seeds. Historical experiment runners also copy training code to preserve hashes; avoid a pre-freeze refactor that would invalidate that provenance.

## Checks performed

Used `rg --files --hidden --no-ignore outputs -g run.json` to inventory 28 saved runs; Python JSON/`hashlib` checks verified the metadata, available hashes and ledger arithmetic described above. Reserved-row checks used only the already-redacted `rates-v2/source.jsonl`. The detailed successes and unavailable paths are in the ignored audit JSON.

For a small read-only hash check from the repository root:

```sh
shasum -a 256 config/regular_season_rates_dataset_v2.json \
  data/processed/regular_season_rates/rates-v2/manifest.json \
  outputs/regular_season_rates/rates_v2/gru_tuning/run.json \
  outputs/regular_season_rates/rates_v2/random_split_80_20_tuned/run.json
```

No model tests were rerun for this documentation-only change. Historical verification was checked as evidence, with current availability limits stated explicitly; final-run implementation tests and fresh checkpoint reproduction remain future gates.
