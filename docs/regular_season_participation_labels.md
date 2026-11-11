# R1 regular-season participation labels

## labels-v3 coverage extension (candidate; feeds rates-v2)

Built November 10, 2026 as **regular-season-participation-v3**, after the R2–R4 benchmark had been run on labels-v2. The changes only extend collection. They were chosen from a coverage review, not from model errors, but the report records `acceptance_rules_frozen_before_model_errors: false`. [rates-v2](regular_season_rate_dataset.md) is built from v3 with both failing gates explicitly waived; R3/R4 were [rerun on it](regular_season_rate_v2_rerun.md).

- **WMT season URLs.** 11 WMT schools returned 404 (or another season) for `/stats/season/YYYY`. Some label seasons by academic year (`/stats/season/2015-16/`); LSU and Georgia Tech use other sport slugs. `config/participation_sources.json` lists candidate paths. A page is used only when its WMT team reports `academicYear == season + 1`. The labels-v2 URL is tried first (except LSU and Georgia Tech, which use their own slugs). No v2 accepted label is lost or changes GP. 54 move from `season_minus_verified_postseason` to `game_level` (same GP) because `--retry-errors` recovered their box scores (Coastal Carolina 2022, Boston College 2023, Florida 2024, Kansas State 2022).
- **StatCrew tier (gated, currently off).** Old Sidearm seasons without a season report often link per-game StatCrew HTML game books with starters, participation lists and individual stats (`scripts/statcrew_participation.py`). The `statcrew_game_level` rules are in `config/participation_acceptance.json` under `statcrew`. They require every regular game to have a parsed report, every stat line to appear in that game's participation list, roster-unique identity with jersey corroboration, production agreement with CFBD, and never GP=0. The tier is accepted only if it agrees with official labels on at least 98% of at least 200 overlapping records. **It fails:** only 12 records can be compared, and 11 match exactly. With looser parsing before review fixes, 40/48 matched; Maryland 2015's StatCrew lists credited 1–3 more games than its season table, which suggests some schools list players who dressed but did not play. Its 31 would-be labels are therefore `statcrew_unvalidated` (unknown).
- **Separate caches.** Raw responses go to `data/raw/regular_season_participation/official_v2/`, an APFS clone of `official_v1` plus new fetches. `official_v1` stays the frozen labels-v2 cache.

Result: **19,486 of 33,491 accepted (+996, all game level: WMT URL fixes, plus retried HTTP 500 box scores)**. Accepted-label SHA-256 is `2103b2126218743527615714a1791c6a9a1276fac3624aae040b766833dbf214`. The +996 records feed 642 same-school outcome uses, 1,041 same-school history uses, 39 transfer outcome uses and 117 transfer history uses. Gains by school: Vanderbilt 145, Miami 137, LSU 134, Iowa 120, Notre Dame 117, New Mexico 111, Virginia 111, Georgia Tech 90, Missouri 18, Kansas State 12, Ball State 1. Accepted outcome uses are now 12,774/17,860 same-school and 897/1,207 transfer. The frozen validation is unchanged at 641/645.

Reproduce (polite, robots-respecting, cache-reusing):

```sh
cp -cR data/raw/regular_season_participation/{official_v1,official_v2}   # APFS clone; once
mkdir -p data/processed/regular_season_participation/labels-v3
cp data/processed/regular_season_participation/{labels-v2,labels-v3}/validation_sample.jsonl
PYTHONPATH=scripts .venv/bin/python scripts/participation_labels.py collect --stage seasons
PYTHONPATH=scripts .venv/bin/python scripts/participation_labels.py collect --stage postseason
PYTHONPATH=scripts .venv/bin/python scripts/participation_labels.py collect --stage statcrew --include-reported
PYTHONPATH=scripts .venv/bin/python scripts/participation_labels.py build
PYTHONPATH=scripts .venv/bin/python scripts/participation_labels.py collect --stage game_level --retry-errors
PYTHONPATH=scripts .venv/bin/python scripts/participation_labels.py build   # repeat the last two until no new requests
```

Sources checked and not usable:

| Source | Reason |
| --- | --- |
| stats.ncaa.org | Blocks automated clients (HTTP 403); not circumvented |
| Kentucky, South Carolina, Arkansas | Publish no machine-readable football stats |
| WMT 2011–12 | Results table only |
| `doc_handler.aspx` links (Duke, Arizona, USF) | Disallowed by robots.txt; respected |
| StatCrew hosts for Tulane, Tulsa and SMU | Gone, and not in the Wayback Machine |
| `*_ftp.sidearmsports.com` (Alabama, Fresno State, Air Force, Minnesota) and `stats.goarmywestpoint.com` | Fail Python TLS hostname checks (wildcard certificates on underscore or mismatched hostnames); TLS verification was not disabled |
| StatCrew PDF game books (FSU, Kansas, Ohio State) | Need a two-column layout parser; possible follow-up |

Built November 10, 2026 as **regular-season-participation-v2**, a dated pre-model revision of v1 (below). This is the R1 deliverable of the [rate plan](regular_season_rate_plan.md): verified regular-season games played (GP) for the player/school/seasons in the [R1 inventory](regular_season_participation.md), collected from official school statistics and matched to our CFBD identities. No model was trained or scored. The original totals artifacts and the reserved 2025 outcomes are untouched.

## Reproduce

From the repository root, after building `inventory-v1`. The collector is polite (≥1.5 s between requests per domain, honors robots.txt) and caches every response, so reruns reuse snapshots:

```sh
PYTHONPATH=scripts .venv/bin/python scripts/participation_labels.py collect --stage postseason
mkdir -p data/processed/regular_season_participation/labels-v2  # v2 reuses the frozen v1 sample; never reselect it
cp data/processed/regular_season_participation/{labels-v1,labels-v2}/validation_sample.jsonl
PYTHONPATH=scripts .venv/bin/python scripts/participation_labels.py build
PYTHONPATH=scripts .venv/bin/python scripts/participation_labels.py collect --stage game_level
PYTHONPATH=scripts .venv/bin/python scripts/participation_labels.py build
.venv/bin/python -m unittest discover -s tests -p test_participation_labels.py -v
```

The `postseason` stage fetches each school/season report and the box score of every excluded (bowl/playoff) game. `build` is offline and writes `game_level_requests.jsonl`. The `game_level` stage then fetches every regular-season box score for those school/seasons and for the frozen validation sample. Repeat `game_level` + `build` until no new requests appear. The 24 missing CFBD schedule snapshots (2011–2020 regular, 2011–2024 postseason) were fetched once with the existing cached-request helper: 24 calls of the 3,000 monthly budget.

| Path | Contents |
| --- | --- |
| [`config/participation_sources.json`](../config/participation_sources.json) | Official domains by CFBD school name; WMT-hosted schools |
| [`config/participation_acceptance.json`](../config/participation_acceptance.json) | Frozen horizon, identity, zero-GP and validation rules, plus dated pre-model revisions |
| `scripts/official_participation.py` | Cached fetcher and parsers (Sidearm Nuxt, classic Sidearm, WMT Games) |
| `scripts/participation_labels.py` | Collection stages, game classification, identity matching, evidence tiers, validation sample |
| `scripts/participation_report.py` | Outputs, coverage and hashes |
| `data/raw/regular_season_participation/official_v1/` | Gzipped raw responses with URL, retrieval time, HTTP status and SHA-256 sidecars (ignored) |
| `data/processed/regular_season_participation/labels-v2/` | `labels.jsonl`, `accepted_labels.jsonl`, `school_seasons.jsonl`, `validation_sample.jsonl` (copied from v1), `validation.json`, `game_level_requests.jsonl`, `report.json` (ignored); `labels-v1/` is kept unchanged |

## Definitions

- **Horizon.** The original numerators are CFBD `seasonType=regular` totals, which **include conference championships**. A game counts when the official game matches a CFBD regular game for that school; bowls and playoffs (CFBD postseason) are excluded. FCS opponents are included. Each official game must match exactly one CFBD game by date (official local date 0–1 days before the UTC start), else a unique same-opponent game within seven days, recorded as a date discrepancy. Any unmatched official game, or completed CFBD regular game missing from the official list, leaves the whole school/season unresolved. `school_seasons.jsonl` is the per-game classification manifest.
- **GP** is the number of accepted games in which the official participation record lists the player. That record includes special teams and players without offensive statistics.
- **Tiers.** `game_level`: counted from every regular-season box score's complete participation list. `season_minus_verified_postseason`: the official season GP minus the player's appearances in each excluded game, verified from that game's complete participation list. `season_no_postseason`: the official season GP when the team played no excluded game. Season-table tiers are used only on Sidearm Nuxt reports.
- **Zero GP** is accepted only at game level, for a player present in the official season table. Absence from a table is unknown, never zero.

## Source findings that shaped the rules

These were found during the pilot and validation, before any model error was inspected. They are recorded as dated revisions in the acceptance config:

- **Sidearm display names and roster IDs are unreliable.** Archived tables relink stat-file rows to roster bios, sometimes by jersey number. Ohio State 2017's 371-attempt #16 row (J.T. Barrett) displays as "Curtis, Kory". Identity therefore uses the raw stat-file name (`nameFromStats`, box `checkName`) and never the Sidearm roster ID.
- **One athlete can be split across rows.** Stat files use name variants (`ALLEN,N` and `ALLEN,NICK`) in different games. Any other same-surname, same-initial row withholds the season tier and requires game-level evidence.
- **Initial-only historical names** (`BURROUGHS, D.`) are accepted only with corroboration: the CFBD roster jersey equals the official uniform, or official regular-season production exactly equals the nonzero CFBD numerator.
- **Box attribution errors exist.** Oregon 2014 bowl boxes credit Pharaoh Brown, who was injured and has official season GP 10, with catches. The numerator check rejects such records.
- **Lossy reports.** Some WMT seasons omit athletes (Purdue 2013 lists 153 of 426 pass attempts). A report is rejected when listed players miss >2 pass attempts, any reception, or >50 rushes of the team total.
- **Season GP horizon errors.** UCF 2016's WMT season GP omits its bowl although the game list includes it. Every season table must credit some player with every played game, or its season tier is withheld.
- **Platform reliability.** Season-tier GP versus game-level GP, over every school/season with complete box sets: Sidearm Nuxt **3,446/3,446** exact, classic Sidearm 308/322, WMT 152/171. Classic Sidearm and WMT season tables are therefore not accepted. Those school/seasons are labeled only at game level.
- **Box participation lists can miss a player (labels-v2).** Found while building the R2 rate dataset, before any rate model was trained: 66 accepted game-level labels on WMT/classic Sidearm schools disagreed with the school's own season GP minus verified postseason, by 1–12 games. Fourteen were GP=0 although the player had regular-season statistics (FIU 2013: season GP 9, 5 receptions, no box appearances). v2 rejects game-level GP=0 when CFBD or official production is nonzero (`zero_gp_contradicts_production`) and, on every platform, makes a game-level count that disagrees with a horizon-verified season table `validation_disagreement`. Unaccepted season tables still never supply the label. This moved 53 records to unknown (62 same-school history, 20 same-school outcome, 4 transfer history and 1 transfer outcome uses). The remaining 13 disagreements are on unverified season horizons, 12 of them UCF 2016's known bowl omission.
- **ESPN full-season GP is not a participation count.** It matches official full-season GP for only 849 of 1,631 comparable records, with differences up to 14 games. It is reported, never used.

## Identity and numerator corroboration

A CFBD player matches exactly one official row by normalized raw name, then suffix-stripped name, then corroborated surname/initial. Ambiguous or uncorroborated matches stay unknown. Where the label uses observed CFBD production, the official season total minus postseason box lines must equal the CFBD regular-season total within 1 count and 5 yards. Of 32,293 numerator checks, 29,823 agree, 1,589 disagree and 881 cannot be derived. **CFBD totals are always the rate numerator.** A disagreeing record is still accepted, flagged `numerator_disagreement` with its largest relative gap, when that gap is at most 15% (count gap / max(CFBD count, 1), yards gap / max(|CFBD yards|, 20)) and identity is a full-name match. These are mostly stat corrections between providers. Larger gaps, which may mean a different game set, a wrong athlete or a misattributed box score, and surname/initial matches stay `identity_or_numerator_contradicted`, with the derived GP kept in `rejected_claims`. R2 should report scores with and without flagged records. Multi-school seasons stay separate school-specific records.

## Validation (frozen sample)

The sample is 40 school/seasons, five per stratum of era (2011–14, 2015–19, 2020, 2021–24) × postseason team, chosen by seeded hash order before collecting their boxes. Every support minimum was met without top-up. Every regular-season box score was collected and GP reconstructed game by game.

| Measure | Result |
| --- | ---: |
| Records with both tiers | 645 |
| Exact agreement | 641 (99.4%; required 98%) |
| GP 1–3 / GP ≥12 / postseason teams | 117/117, 157/157, 356/357 |
| Historical 2011–16 / 2020 | 181/181, 164/164 |
| No label production | 86/89 |

All four disagreements are WMT season GP credits absent from every box list. That systematic cause led to the WMT game-level-only rule above. Both sources are official publications of the same stat crew's files, so this validates scope, aggregation and identity linkage, not the underlying participation flags.

## Coverage

Accepted: **18,490 of 33,491 player/school/seasons** (game level 7,652; season minus verified postseason 6,338; season without postseason 4,500), including 51 game-level verified GP=0 and 471 flagged `numerator_disagreement`. Accepted-label SHA-256 `f0c75c56e77e86466acdece0440e24db19a4fe7f3a8f4e4bd9bdf0906130a61a` (`report.json` holds input/output hashes). Of 1,914 school/seasons, 1,212 have an accepted horizon.

Outcome slots with an accepted GP > 0 (rate-label candidates; every original example has an observed count/yard pair):

| Cohort | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | All |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Same-school | 795/1,649 | 973/1,703 | 1,049/1,697 | 1,209/1,750 | 1,102/1,737 | 1,226/1,677 | 1,085/1,522 | 1,212/1,698 | 1,149/1,536 | 1,223/1,492 | 1,109/1,399 | 12,132/17,860 |
| Transfer | | | | | | | | 97/147 | 162/259 | 262/342 | 334/459 | 855/1,207 |

By position (transfer / same-school): QB 180/277, 1,685/2,489; RB 172/241, 3,208/4,673; WR 382/516, 5,087/7,608; TE 121/173, 2,152/3,090. Three 2024 transfer outcomes have verified GP=0 (858 transfer GP labels). History slots: 18,207/36,629 same-school and 1,943/2,933 transfer uses accepted.

Against the original `retrospective-v1` folds:

| Split | 2023 fold | 2024 fold |
| --- | ---: | ---: |
| Pretraining (same-school) | 9,800 / 14,969 | 11,023 / 16,461 |
| Transfer training | 259 / 406 | 521 / 748 |
| Dev held-out | 262 / 342 | 334 / 459 |
| Flagged `numerator_disagreement` (pretraining / train / held-out) | 278 / 16 / 12 | 315 / 28 / 14 |

The final refit would have 855/1,207 transfer and 12,132/17,860 same-school rate labels. The 592 reserved 2025 transfer examples have no participation labels yet; they need the same collection and audit at R5.

Unresolved records by reason (`report.json` has the full breakdown): no usable season report 6,641; school/season scope unresolved 3,039; no official name match 3,383; numerator contradiction beyond the accepted rule 281; game level required but unavailable 895 (HTTP 500 boxes, failed linkage or box consistency checks, ambiguous split rows); uncorroborated or ambiguous identity 418; game-level count contradicted by the season table or by production 53 (v2); no registered source 108.

Coverage is incomplete and selective. Older seasons (2011–2015) often have no archived report: 246 Sidearm season pages carry no cumulative statistics. Several schools publish no machine-readable report, and 95 school/seasons (mostly FCS histories) have no registered source. Of the 3,383 unmatched records, 3,117 had no production that season (largely redshirts or non-participants), but they remain unknown, not zero. Accepted labels therefore skew toward schools with complete official archives. R2 must report retention by school/season source and must not claim unconditional availability coverage.

## Remaining limits

- Fold- and position-level support is checked in the [R2 support check](regular_season_rate_support.md): the hard rules pass, and the 5-pair 2023 internal TE scale is kept as specified.
- One FIU 2017 same-school record keeps game-level GP=0 although its unverified-horizon season table reports 5 and it has no statistics; three other FIU 2017 zeros were impossible. Neither v2 rule covers it, so it is retained and noted.
- About 50 box scores returned HTTP 500; affected school/seasons stay unresolved and can be retried.
- Unregistered sources (FCS histories, a few FBS schools whose stats pages are not WMT/Sidearm-parseable, older empty archives) could be filled from NCAA or PDF cumulative reports in a later revision.
