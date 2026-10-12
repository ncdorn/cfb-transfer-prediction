# Same-school pretraining data audit

Audited October 11, 2026. Outcome seasons **2014–2024**; history sources **2011–2024**. Counts describe internally linked CFBD examples before final identity/cohort review. No training has been run.

## Dataset size

31,398 athlete/school/outcome-year transitions, 14,572 unique continuer IDs, and 134 schools. **18,533 observed count-and-yard pairs from 9,255 unique labeled athletes** (59.0% of continuers). 12,865 pairs remain unknown. Count-only or yard-only pairs: 0. Explicit observed zero counts: 4; these do not establish zero yards or zero participation. Missing targets are never assigned zero.

| Prior-roster position | Continuers | Observed count/yard pairs | Unknown pairs | Unique labeled athletes |
| --- | --- | --- | --- | --- |
| QB | 4,215 | 2,552 | 1,663 | 1,303 |
| RB | 6,998 | 4,903 | 2,095 | 2,422 |
| WR | 13,758 | 7,916 | 5,842 | 3,944 |
| TE | 6,427 | 3,162 | 3,265 | 1,586 |
| **Total** | 31,398 | 18,533 | 12,865 | 9,255 |

Position-specific unique counts sum to the overall unique count in these returned records. Historical position availability remains unverified; head selection currently uses the prior-year endpoint's returned roster position.

## Outcome-season breakdown

| Outcome year | QB | RB | WR | TE | Observed pairs | Unknown pairs |
| --- | --- | --- | --- | --- | --- | --- |
| 2014 | 249 | 410 | 740 | 253 | 1,652 | 1,049 |
| 2015 | 256 | 420 | 772 | 260 | 1,708 | 1,225 |
| 2016 | 254 | 434 | 764 | 255 | 1,707 | 1,131 |
| 2017 | 253 | 461 | 785 | 266 | 1,765 | 1,076 |
| 2018 | 235 | 492 | 749 | 288 | 1,764 | 1,095 |
| 2019 | 240 | 475 | 748 | 280 | 1,743 | 1,008 |
| 2020 | 217 | 430 | 677 | 282 | 1,606 | 1,575 |
| 2021 | 231 | 491 | 733 | 340 | 1,795 | 1,453 |
| 2022 | 209 | 427 | 683 | 321 | 1,640 | 924 |
| 2023 | 216 | 460 | 626 | 315 | 1,617 | 1,103 |
| 2024 | 192 | 403 | 639 | 302 | 1,536 | 1,226 |
| **Total** | 2,552 | 4,903 | 7,916 | 3,162 | 18,533 | 12,865 |

The 2021–2022 pilot had 5,812 continuers and 3,435 observed pairs. All FBS schools had roster records in its source years. A sample of three labeled IDs per position was inspected across the paired roster and stat joins; this is internal linkage review, not independent identity validation.

## Temporal folds and repeated athletes

| Held-out season | Permitted pretraining outcomes | Observed pairs | Unique labeled athletes | Overlapping held-out athletes | Earlier overlapping pretraining rows |
| --- | --- | --- | --- | --- | --- |
| 2023 | 2014–2022 | 15,380 | 7,800 | 273 / 362 | 541 |
| 2024 | 2014–2023 | 16,997 | 8,544 | 349 / 510 | 673 |
| 2025 | 2014–2024 | 18,533 | 9,255 | 418 / 638 | 687 |

Every example uses only histories in `s-3`, `s-2`, and `s-1`, before its August 1, 00:00 UTC prediction cutoff. Prior-school roster position defines QB ATT/YDS, RB CAR/YDS, or WR/TE REC/YDS. Outcome-season roster membership is retrospective cohort evidence, never a feature or evidence of return intent known by the cutoff. No 2025 outcome snapshot is used in this corpus.

Overlap compares each fold's earlier labeled pretraining athlete IDs with eligible, labeled transfer athletes in that held-out season from `outputs/phase0_final_check.json`. This is allowed in the chronological benchmark and disclosed; an athlete-purged experiment must remove held-out IDs from both pretraining and transfer training and refit preprocessing. Internal chronological validation must impose its own earlier pretraining boundary.

## History depth

| Observed prior stat seasons | Labeled transitions |
| --- | --- |
| 0 | 3,866 |
| 1 | 6,604 |
| 2 | 4,965 |
| 3 | 3,098 |

Depth counts any observed passing/rushing/receiving stat season attributed to one unambiguous same-ID/name roster school; history may include an earlier different school. It does not count outcome stats, assume missing histories are zeros, or certify complete feature vectors. Zero observed history remains explicitly masked. Transfer-specific history-depth counts have not been finalized.

## Join rules and exclusions

Require one unambiguous athlete ID/name/school/position record in each adjacent roster, the same school and normalized full name in both, and FBS membership in both seasons. Repeated identical identity records are collapsed; conflicting identity records remain ambiguous. Season/category responses and duplicate stat fields fail validation. Known outcome-year portal entries involving the same school/name, including entries with no destination, exclude a transition conservatively; portal dates do not establish destination availability at the cutoff. Stats credited to another outcome school also exclude the transition. Portal absence does not establish continuity; adjacent rosters do.

| Exclusion reason | Prior-season candidate athletes / transitions |
| --- | --- |
| absent outcome roster unknown departure | 16,129 |
| ambiguous outcome roster id | 81 |
| ambiguous prior roster id | 100 |
| conflicting outcome portal record | 120 |
| different outcome school | 3,209 |
| school not fbs in outcome | 122 |

Exclusion reasons are mutually exclusive, in audit-check order. A candidate is a unique prior-year ID with at least one QB/RB/WR/TE FBS roster entry; conflicting records are counted once. Missing outcome rosters represent unknown departures, not zero-production stayers. Dropped candidate count: 19,761. Repeated identity rows collapsed across source years: 0. Outcome-position changes among accepted continuers: 0. Labeled stat/roster display-name disagreements: **673**, retained as flags for alias/identity review rather than treated as verified aliases.

## Coverage, provenance, and limitations

FBS schools without returned roster records: none. New Mexico State has no returned passing/rushing/receiving stats for 2020.

- Data sources: CFBD `/roster`, `/teams/fbs`, `/stats/player/season` with `seasonType=regular` and explicit passing/rushing/receiving categories; `/player/portal` for outcome years 2021–2024. Official references: [teams](https://api.collegefootballdata.com/api/teams), [stats](https://api.collegefootballdata.com/api/stats), [players](https://api.collegefootballdata.com/api/players), and [account usage](https://api.collegefootballdata.com/api/info), checked October 11, 2026.
- Source URLs, retrieval timestamps, record counts, SHA-256 hashes, audit-script hash, and transfer-overlap report hash are recorded in `outputs/same_school_audit.json`. Retrieval times do not establish historical feature availability.
- Initial account check: 3,000 monthly calls, 548 used, 2,452 remaining. Pilot: 10 new data calls; historical expansion: 35; total: 45. Account information calls consume additional usage. Cached 2025 transfer identities are used for overlap accounting only.
- No box-score zero reconciliation was attempted for this corpus. Unknown labels remain masked/excluded; the labeled subset may underrepresent zero-production continuers. The size is an observed-label lower bound before identity review, not a complete next-season opportunity dataset.
- Pre-2021 portal coverage is unavailable. Same-ID continuity is affirmative internal evidence, but historical aliases/ID stability still need independent review. No claim is made that every historical transfer was recorded. Across all shared roster IDs, returned positions are unchanged in every adjacent-year comparison; season-specific historical position availability remains unverified. The position breakdown uses the prior-year endpoint's returned field and is not certified cutoff-valid historical position.
- Season-level presence does not establish complete feature coverage, dated roster predictors, injury/playing-time labels, or gains from pretraining. Review 2020 pandemic-era distribution differences during modeling.

## Reproduce

From the repository root with the cache populated:

```sh
.venv/bin/python scripts/audit_same_school.py
.venv/bin/python -m unittest discover -s tests -v
```

For an empty/partial cache, export `CFBD_API_KEY`, check monthly remaining usage and estimate missing snapshots, then run:

```sh
.venv/bin/python scripts/audit_same_school.py --fetch-missing
```

To reproduce the recent pilot:

```sh
.venv/bin/python scripts/audit_same_school.py \
  --start-year 2021 --end-year 2022 --output outputs/same_school_pilot.json
```

Default execution is offline and fails on a missing snapshot. `--fetch-missing` uses the existing CFBD client sequentially and reuses cached responses. The script does not load `.env`. The transfer overlap report is required at `outputs/phase0_final_check.json`; raw snapshots and report JSON are ignored by Git. Final feature construction, identity/alias adjudication, unknown-target reconciliation where justified, and compute budgeting precede training.
