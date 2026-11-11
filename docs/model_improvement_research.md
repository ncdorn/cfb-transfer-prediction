# Model improvement research

Research following the Will Howard comparison on November 9, 2026. These are proposals and exploratory development diagnostics, not revisions to the frozen Phase 5 selection. No model was trained, no CFBD data request was made, and no 2025 prediction or error was examined. The existing final-test contract remains intact.

The strongest next step is a small, interpretable expansion of exposure, origin/destination context, and expected opportunity, accompanied by a training-objective ablation. Larger networks have already reduced training error while worsening development error in the [capacity diagnostic](mlp_bias_diagnostic.md).

## What the existing errors tell us

Fresh calculations use the frozen 342/459 held-out rows in 2023/2024, saved selected-model predictions, and the existing evaluation scales. Generated evidence is in `outputs/model_improvement_research/diagnostics.json` and `fixed_blend.json`; each records its source hashes or protocol and the 2025 exclusion. Main-score contributions reconstructed from per-position residuals match the published scores to within 1e-12.

- WRs comprise **45.6% / 44.1%** of transfer-training rows; TEs comprise **9.4% / 12.8%**. The primary score gives each position 25%. The present neural loss averages scaled count/yard Huber losses over all rows, so it does not directly optimize the reported equal-position yards objective. Position-dependent target scales create another difference; simple class balancing alone does not fully align the objectives.
- RBs contribute **32.3% / 30.6%** of the selected scratch GRU's total normalized score. Improvements should address every position; Howard is an illustration, not a model-selection target.
- Players above their position's **training-cohort** yards 75th percentile account for **36.4% / 38.9%** of total score. These outcome-defined slices locate errors descriptively. Underprediction within a high-outcome slice does not, by itself, prove poor calibration or justify increasing every prediction.
- The cached prior-year team aggregates contain **3–15 games** across the 2021–2024 transfer cohorts. Models currently receive team totals without the games denominator. Prior-team context is available for all **1,207 pre-2025 transfers**; prior destination games are present for **1,194/1,207**. Missing values must retain masks.

Howard's example also involves efficiency, not just opportunity:

| Measure | Prior season | Scratch GRU forecast | Actual 2024 regular season |
| --- | ---: | ---: | ---: |
| Passing attempts | 358 | 269.1 | 314 |
| Passing yards | 2,643 | 1,964.7 | 2,860 |
| Yards divided by attempts | 7.38 | 7.30 | 9.11 |

Forecast values average seeds. Their ratio is a diagnostic ratio of two independent regression outputs, not a separately trained efficiency forecast. It suggests testing features that distinguish both workload and production per opportunity. It does not establish what caused this individual miss.

## Recommended experiments, in order

### 1. Add exposure and relative team context

Start with fields already in the cache: prior team games, pass/rush attempts per game, pass/rush yards per game, and contrasts between origin and destination. Keep current totals and masks initially so this is an added-information ablation. A total of 300 attempts across six games conveys something different from 300 across twelve games.

Then add prior player workload relative to the prior team's workload: QB attempt share, RB carry share, and WR/TE reception share. For efficiency, include passing yards per attempt, rushing yards per carry, and receiving yards per reception, with explicit denominator/missingness indicators and training-only regularization for small samples. These are production rates, not participation measures.

**Important implementation constraint:** cached player histories are explicitly regular-season statistics, while cached team aggregates have games counts up to 15. Reconcile team/player horizons before computing shares; do not silently divide regular-season player totals by all-season team totals. Team per-game predictors can use a clearly documented prior full-season horizon, but genuine workload shares need matching games and category definitions. Team rushing attempts may also include QB carries and sacks; that denominator measures a share of team rushing, not RB-only competition. [CFBD team-stat operation](https://api.collegefootballdata.com/api/stats)

This requires a new feature/dataset version. Extend both transfer and same-school inputs consistently for matched scratch/pretrained comparisons; older same-school team aggregates will need a separate cache/coverage audit. Do not manufacture empty historical context for pretraining.

### 2. Match the training objective to the selection metric

Hold architecture and inputs fixed, and compare the existing objective with position-balanced normalized yards loss. Keep count prediction as an explicitly weighted auxiliary task. Compare a balanced Huber version with normalized absolute error in a very small declared search; chronological inner validation still chooses duration.

For a complete-label batch, the desired yards objective is:

```text
mean over positions p [mean over rows i in p |predicted_yards_i - yards_i| / evaluation_scale_p]
```

Use only training-partition scales at each boundary. Implement batches or accumulated losses so each position's weighting remains correct; do not drop absent positions or insert arbitrary zeros. A full-epoch stratified reduction is preferable to unstable inverse-frequency weighting inside tiny batches. Count and yard units remain separate.

This is a measurable objective mismatch, not proof that changing it will help. Huber smoothing and the auxiliary task may currently regularize effectively. The experiment should report both positions/targets, both years, and athlete-purged behavior.

### 3. Model expected opportunity at the destination

Add a small set of dated predictors: whether the previous primary producer departed before cutoff; remaining prior workload among verified returners; number of credible competing transfers; and explicit preseason expectations of the incoming player's role. Separate an analyst's expectation from a confirmed starter announcement. Include source and uncertainty flags.

CFBD documents player usage and returning-production endpoints. The latter is described as a forward-looking preseason dataset, but a historical year in today's response does not establish its exact August 1 vintage. Audit historical snapshots before including either current-season roster-derived returning production or departure/competition features. Prior completed-season usage is a simpler initial target, with its own attribution and horizon checks; see the [workload-share ablation](regular_season_rate_usage.md) (run; not adopted). [CFBD players](https://api.collegefootballdata.com/api/players), [availability and revision notes](https://api.collegefootballdata.com/data-availability)

Howard is a useful cutoff test: Ohio State's official starter announcement was published **August 16, 2024**, describing the decision made Thursday. That is after our cutoff. Laub's earlier expectation could be eligible as archived analyst evidence; the later confirmed role could not. [Ohio State announcement](https://ohiostatebuckeyes.com/news/2024/8/16/football-will-howard-named-ohio-states-starting-quarterback)

Initially audit a complete, fixed development cohort rather than collecting only prominent successes. If manual role coverage is narrow or selective, compare all models on an explicitly covered subset and report missingness. Do not impute "backup" from a missing article. Automated text extraction must attach exact archived evidence; an LLM's current knowledge is not historical evidence.

### 4. Preserve and diagnose pretraining's robustness benefit

Main development favors scratch, but athlete-purged development favors pretraining. Keep both as serious candidates. Test one fixed recent-season pretraining window or declared recency weighting, with all affected transformations and checkpoints refitted. Compare against the unchanged full-history corpus at matched settings and compute. Do not select a year window using the two outer development scores repeatedly.

The same-school corpus lacks verified-zero pairs, but the [label diagnostic](phase4_label_diagnostic.md) found most excess GRU error among other labeled outcomes. A verified-zero completeness audit is worthwhile; treating unknowns as zeros or oversampling high producers without checking calibration is not. Corrected labels require a new dataset version and matched retraining.

Research on continuous-target imbalance provides possible weighting methods, but those methods do not establish the correct weighting for our fixed population score. Prioritize the explicit position/objective mismatch before outcome-density weighting. [Yang et al., ICML 2021](https://proceedings.mlr.press/v139/yang21m.html)

### 5. Represent production uncertainty explicitly

Explore a small model of verified no-production versus other observed production, paired with a conditional production model or a few output quantiles. A verified zero is not a DNP/injury label. Missing labels remain unknown. Such a model could distinguish "likely limited role" from "uncertain role with substantial upside."

Keep its central forecast consistent with the scoring target: absolute error rewards a conditional median, while expected yards is a different quantity. A probability-times-positive-mean output generally targets a mixture mean, not its median. Likewise, multiplying separately predicted average workload and efficiency generally does not recover expected total production. Test the joint formulation rather than assuming it is an improvement.

Prediction intervals would improve communication even if the point score stays unchanged. Measure coverage and width separately in each forward year; chronological shifts limit any distribution-free coverage claim.

### 6. Consider modest representation changes after the input tests

If better inputs show value, a small numerical-embedding layer is a more focused architecture experiment than a much larger GRU or transformer. Published numerical-embedding experiments show improvements across tabular backbones, including MLPs; applicability to our small football cohort remains untested. Keep capacity matched and fit feature knots/scales on training rows only. [Gorishniy et al., NeurIPS 2022](https://arxiv.org/abs/2203.05556)

Destination-roster attention remains lower priority because reliable cutoff-dated membership is the hard prerequisite. Restoring excluded identities with independent evidence could add more useful information than another architecture sweep.

### 7. Measure playing time directly with PFF snap counts

*Added November 10, 2026.* As of that date we found no per-game depth charts or snap counts for college football in CFBD or ESPN. The checks (responses not cached):
- **CFBD:** none of the 93 paths in `https://api.collegefootballdata.com/api-docs.json` covers depth charts, snaps, starters or lineups.
- **ESPN core API:** `…/college-football/seasons/{2018,2024,2025}/teams/333/depthcharts` returned HTTP 400, "Depth charts not supported".
- **ESPN site API:** `…/teams/333/depthcharts` returned an empty list and ignored `season`.
- **ESPN per-game roster:** for event 401628374 (team 333), all 133 entries had `starter: false` and `didNotPlay: false`.

GP counts any appearance, and CFBD `/player/usage` credits only plays where the player handled or was targeted with the ball. Neither tells a starter from a rotational player. PFF reports charting snaps for FBS games, including offensive snaps by alignment, routes run and pass-block snaps. Its historical coverage years are unverified here.

Possible uses, all from prior completed seasons only:
- snaps per game and share of team snaps per history slot, as an exposure measure better than GP;
- production per snap or per route run (for example, yards per route run), separating efficiency from opportunity;
- starter/rotation indicators derived from snap share, replacing the missing depth charts;
- OL and defensive exposure if targets ever extend beyond QB/RB/WR/TE.

Outcome-season snaps are never features. They could later define a playing-time target, which would be a separate endpoint revision.

Constraints before use:
- **License.** The data are paid. Confirm the terms allow model training and, if this becomes a product, derived outputs.
- **Coverage.** Confirm PFF's historical FBS coverage reaches the slots we need (2011 onward for same-school pretraining). Masked earlier seasons would make the pretraining inputs uneven.
- **Identity.** Build a PFF-to-CFBD player crosswalk. Ambiguous matches stay unknown.
- **Horizon.** Restrict to completed CFBD `seasonType=regular` games so snaps match the existing numerators.
- **Versioning.** Snap features need a new dataset version and the same added-information ablation as the [workload-share ablation](regular_season_rate_usage.md), which was run and not adopted.

Run the cheaper workload-share ablation first. Pursue PFF if workload share helps, or if exposure remains the largest unexplained error.

## One cheap idea checked immediately: fixed ensembling

I declared and evaluated one **50/50 blend of the selected scratch and pretrained player-only GRUs**, matching seed 0 with seed 0, etc. There was no fitted weight or weight search. Scores average the three blended models' errors; they are not errors from averaging all three seeds into one forecast.

| Model | Main development | Athlete-purged development |
| --- | ---: | ---: |
| Scratch GRU | 0.625576 | 0.660063 |
| Pretrained GRU | 0.630501 | 0.631757 |
| Fixed 50/50 blend | 0.626998 | 0.635153 |

The blend slightly worsens the main score by +0.001422 (athlete interval [-0.002008, +0.004870]) and improves purged score over scratch, while remaining worse than pretraining there. It does not dominate either regime and is not promoted. Howard's blend is about 1,958 yards, so it does not address that individual miss. Full per-year scores and both grouped intervals are in `fixed_blend.json`.

## Suggested first implementation round

Keep the frozen Phase 5 artifacts as the reference. Declare a separate exploratory revision with a maximum of six configurations, the existing three seeds, chronological duration selection, model-size/epoch ceilings, and the remaining shared compute allowance. Do not open 2025 while deciding among them.

1. Audit matched statistical horizons and the few proposed new fields before building a dataset revision.
2. Run the current selected GRU unchanged, then exposure/context inputs only, then objective alignment only, then their combination. Count these as four declared configurations; use the remaining two only for a predeclared auxiliary-loss setting or pretraining counterpart.
3. Report both years and every position/target; use fixed athlete- and destination-grouped comparisons. Confirm any candidate on the corresponding athlete-purged fits without choosing new settings from that sensitivity.
4. Audit role/competition sources separately. Add them only once coverage and cutoff evidence support a fair cohort comparison.

Use the original primary score for selection. Retain raw errors, zero-production coverage and calibration diagnostics so a gain is not purchased by systematically inflating everyone. A new development winner would require an explicitly documented contract revision before the final test, not silently replacing the frozen model.
