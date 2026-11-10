# Prior games played and per-game production

This development experiment adds prior player games played and matching production rates to the selected scratch player-only GRU. It keeps the existing regular-season player history and predicts the same regular-season count/yard targets. The original Phase 5 contract remains a preserved reference; no 2025 outcome enters this experiment.

## Feature and source contract

Each of the three history tokens can add:

1. Reported games played in that completed prior full season.
2. Position-appropriate full-season count divided by those games: QB attempts, RB carries, or WR/TE receptions.
3. Position-appropriate full-season yards divided by those games.

All three values have explicit observation masks. Existing regular-season totals, masks, roster flags and calendar offsets remain present. Missing games stay unknown. Zero reported games are also masked because the provider sometimes returns zero despite positive production; the absence of production does not independently verify zero participation. No per-game zero is fabricated. Players are never removed from evaluation for missing exposure.

The added features use ESPN's athlete-season statistics with cumulative season type `3`, including postseason. Their games and production numerators come from the **same response and horizon**. The original regular-season numerator is never divided by the new full-season denominator. Only history seasons 2018–2023 are requested for the pre-2025 transfer cohort; every history year must precede its example's outcome year.

The source audit found that CFBD's season overview counts distinct games in its player-stat table without a regular-season restriction. That does not establish appearances in games without recorded stats. ESPN's regular-season responses also contain historical inconsistencies: for example, Howard's 2022 regular-season response reports zero games despite positive passing production. Those responses are not used. [CFBD implementation](https://github.com/CFBD/cfb-api-v2/blob/main/src/app/players/service.ts)

ESPN cumulative responses report Howard's 2020/2021/2022/2023 appearances as 9/5/7/12. Independent checks exposed a remaining discrepancy: Kansas State's 2022 spring prospectus reports **six**, not five, appearances in 2021. That athlete-season's games and rates are masked through `config/player_exposure_source_review.json`; no value is silently corrected. Reported participation is not independently certified for every athlete. Source snapshots retain URLs, retrieval times, status codes and hashes. These retrospective records remain subject to provider corrections. [Kansas State prospectus](https://www.kstatesports.com/documents/download/2022/3/7/2022_K_State_Spring_Prospectus.pdf)

This is **games played**, not games started, snaps, healthy games or injury status. Participation in one snap and a full game both count as one appearance. A low count may reflect role, injury, suspension, eligibility or other causes. Injury attribution requires separate evidence. New fields are collected only for already verified, stat-observed history slots in this first revision, so they do not resolve participation for every unknown historical season.

## Reproduce

Use the populated Phase 1 dataset and preserved Phase 4/5 runs. No API key or new Python dependency is needed for these public ESPN snapshots:

```sh
.venv/bin/python scripts/player_exposure.py plan
.venv/bin/python scripts/player_exposure.py fetch --workers 4 --transport curl
.venv/bin/python scripts/player_exposure.py build
LOKY_MAX_CPU_COUNT=1 .venv/bin/python -m unittest discover -s tests -p test_player_exposure.py -v
LOKY_MAX_CPU_COUNT=1 .venv/bin/python scripts/diagnose_player_exposure.py run
.venv/bin/python scripts/diagnose_player_exposure.py verify
```

The initial scope requires 2,125 unique athlete-season requests. Fetching reuses saved snapshots and requires the uncached request count to fit the explicit `--max-requests` ceiling (default 2,200). At most eight requests run concurrently; default concurrency is four. The default transport uses Python's standard library. The command above explicitly selects the installed `curl` client because Python's HTTPS connection was slow/unreliable in this environment; there is no automatic transport fallback. Access/rate-limit/server failures stop fetching without automatic retries; source absence is recorded as unknown. The build is strictly offline and fails if any required snapshot is missing or malformed.

Use new `--output-dir` values for repeated builds and training runs. `--dataset-dir`, `--raw-dir`, `--exposure-dir` and `--config` support alternate input locations where applicable. For repeats, copy `config/player_exposure.json` and set `prior_run` to the latest cumulative-compute record. The [temporary locked environment](phase4_pretraining.md#reproduce) can replace `.venv/bin/python` when the project environment contains cloud placeholders; set `PYTHONPYCACHEPREFIX=/private/tmp/cfb-phase5-pycache` there.

## Controlled experiment

The configuration declares five variants before examining their development scores:

| Variant | Original history | Added input channels | Exposure information |
| --- | --- | --- | --- |
| `baseline` | Retained | None | None; must reproduce the frozen control exactly |
| `masked_exposure` | Retained | Six | All added values/masks hidden; capacity/initialization control |
| `games` | Retained | Six | Games and its mask only |
| `games_and_totals` | Retained | Six | Games and matching full-season count/yards totals |
| `games_and_rates` | Retained | Six | Games, count/game, yards/game and their masks |

The four expanded variants share a 13-field timestep and identical seeded initialization. They differ in which new channels are observed and whether production is expressed as totals or rates. Matching full-season totals use the same observed-value support as rates (positive known games), so the comparison isolates the representation rather than adding postseason information only to one variant. The unexpanded control retains its original seven-field timestep. The GRU width remains 48, transfer learning rate 0.001, encoder multiplier 0.1, and weight decay 0.1. The count/yard Huber objective is unchanged.

Original history/target transformations still use each fold's permitted same-school corpus. Added exposure transformations are fitted **only on transfer-training histories**, separately by position and pooled across the three observed history slots. They are refitted for internal chronological duration selection and outer training. Held-out histories never fit moments. Unknown values are mean-imputed in scaled space with explicit masks; their stored raw values remain unknown.

Internal early stopping, 200-epoch ceiling, seeds 0/1/2, batch size 64, parameter cap and shared 12-hour development allowance remain unchanged. A fresh pilot gates compute. Every variant refits after choosing its own duration on the internal chronological split. No hyperparameter search or automatic replacement of the Phase 5 choice is introduced.

The report preserves both development years, each seed, position/count/yard errors, and low/greater/unknown prior-games slices. These are exposure slices, not injury groups. Paired athlete- and destination-grouped intervals compare the new variants with the control, rates with games alone, and full exposure with the same-width masked control.

`history_trends.json` describes unique adjacent historical seasons among eventual transfers, comparing full-season totals with per-game rates. Its seven-or-more-games sensitivity is not a health filter. The selected cohort and changing roles prevent treating these descriptive changes as a causal effect of experience. The network is not constrained to predict monotonic production growth.

## Artifacts and verification

- `data/raw/espn_exposure/YEAR_PLAYER.json`: source responses and access status.
- `data/processed/player_exposure/exposure.json`, `manifest.json`, `history_trends.json`: versioned feature sidecar, coverage/provenance and historical-rate diagnostic. The frozen dataset is not overwritten.
- `outputs/player_exposure/development/run.json`, `predictions.jsonl`, `checkpoints/`, `summary.md`, `verification.json`: measured fits, compute, metrics, comparisons and checkpoint reproduction.

Verification checks source/view hashes, exact frozen held-out IDs/order, unchanged reference artifacts, fold-local preprocessing, duration lineage and every saved checkpoint's predictions/metrics. The retrained seven-field control must reproduce the original scratch GRU predictions exactly.

The changes use the existing training implementation. Its input width now comes from the preprocessor; the default seven-field network and old checkpoint shapes remain supported. Full-season exposure can improve representation of a shortened prior season, but it cannot reveal why a game was missed or predict next season's health with certainty.

## November 10 development results

All 2,125 requested snapshots are accounted for. Across the 3,621 history slots in the 1,207 transfers, games are observed in 2,244 slots. Another 1,340 slots retain their original unverified/unobserved-history status; 33 have zero-game/production contradictions, one has an unverified zero-game count, one has the independently documented participation conflict, and two refer to unavailable source records. Slots can reuse the same athlete-season response, so these are not unique-athlete counts.

| Model | 2023 | 2024 | Equal-year mean |
| --- | ---: | ---: | ---: |
| Original GRU, exactly reproduced | 0.613732 | 0.637420 | **0.625576** |
| Same-width masked exposure control | 0.614425 | 0.638469 | 0.626447 |
| Added games played | 0.618373 | 0.645536 | 0.631955 |
| Games plus matching full-season totals | 0.623140 | 0.643024 | 0.633082 |
| Games plus matching per-game rates | 0.618777 | 0.640183 | 0.629480 |

Lower is better. Adding games and rates changes the primary score by **+0.003905** versus the original model; its athlete interval is [-0.002423, +0.010192] and destination interval is [-0.002688, +0.010561]. The point estimate worsens in both years, while the intervals include zero. This does not establish a reliable benefit or a definitive harm from the added rate features.

Rates improve the point estimate relative to matching full-season totals by -0.003602, but both intervals include zero (athlete [-0.007684, +0.000342]; destination [-0.007703, +0.000547]). Games alone worsen the original score by +0.006379, with both conditional intervals above zero. No variant is promoted and no further settings were searched in response.

Howard's predicted 2024 regular-season yards change from **1,964.7** in the original model to **1,939.9** with games and rates, versus 2,860 actual yards. His previous full season had 12 reported appearances, so simply adding a prior shortened-season indicator does not explain or fix this example. These are averages of the three seeds, not separately optimized player forecasts.

### Does experience imply increasing production?

The historical diagnostic contains 1,112 unique adjacent-season transitions in this selected transfer cohort. Median per-game yards changes are +11.5 for QBs, -0.3 for RBs, +3.8 for WRs and +2.0 for TEs. There are **87 transitions** where full-season yards declined while per-game yards held steady or rose. This confirms that season totals can obscure changes in exposure, without attributing those changes to injury.

Requiring at least seven reported appearances in both seasons gives:

| Position | Transitions | Median yards/game change | Fraction with lower yards/game |
| --- | ---: | ---: | ---: |
| QB | 75 | +16.1 | 42.7% |
| RB | 106 | +1.8 | 46.2% |
| WR | 209 | +7.8 | 34.9% |
| TE | 44 | +1.9 | 36.4% |

The medians support a typical increase in this subset, but declines remain common. Seven appearances does not verify health or a stable role, and this selected cohort does not identify the effect of aging. A lower conditional forecast need not mean the network predicts loss of ability; future workload, team changes and uncertainty remain relevant.

### Verification and limits

All **61 repository tests pass**. All **30 saved transfer checkpoints** reproduce predictions and metrics exactly, including the original control. Networks contain 11,240 parameters for the control and 12,104 for the expanded variants. Recorded cumulative development compute is **0.316724 CPU hours** of 12, with **0.001180 pilot hours** of the separate 0.5-hour allowance. Data collection time is separate from model compute.

The HTTPS client encountered timeouts/service failures during retrieval. Successful records were preserved; failed transport requests were never converted to missing participation. The final remaining responses were retrieved through a connection-reusing native curl batch, then imported into the same audited snapshot schema. A future fetcher optimization could reuse one connection across requests rather than starting a client for every athlete-season. No CFBD quota was consumed.

This first experiment adds historical exposure as a predictor; it does not train a future-games/injury head or change the target to yards per game. Participation coverage and provider discrepancies remain limitations. The original data, reference predictions, Phase 5 contract and reserved 2025 evaluation are preserved.
