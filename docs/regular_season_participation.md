# R1 participation inventory and initial source review

Started November 10, 2026. **Superseded for labels by [R1 official participation labels](regular_season_participation_labels.md)**, which collect, match and validate the official reports this inventory scoped. This page documents the request inventory and feasibility probes; its statements that no labels are accepted describe the inventory only. The participation audit remains pending, every GP observation mask is false, and no regular-season rate/model run is authorized by this inventory. The [rate plan](regular_season_rate_plan.md) remains the governing contract. The original totals artifacts and reserved 2025 outcomes are preserved.

## Reproduce the inventory

From the repository root with the populated original Phase 1 cache:

```sh
.venv/bin/python scripts/regular_season_participation.py \
  --output-dir data/processed/regular_season_participation/inventory-v1-current
.venv/bin/python -m unittest discover -s tests -p test_regular_season_participation.py -v
.venv/bin/python -m unittest discover -s tests -p test_phase1_dataset.py -v
```

Use a new output directory for repeats. The script takes no API key, makes no network requests, and uses only the standard library. It verifies the archived source/review table hashes and the hashes of referenced production/identity snapshots before writing. Missing required snapshots, changed hashes, duplicate examples/games, invalid counts/masks, identity collisions and cutoff violations fail loudly. Optional uncached participation/schedule candidates are inventoried as unavailable evidence; they never trigger a fetch or become zero labels.

`--dataset-dir`, `--cfbd-dir`, `--exposure-dirs` and `--source-review` select alternate inputs. Original source-table paths must still resolve to their archived snapshots. The planning configuration is not consumed by this script; scope is explicitly restricted to transfer outcomes 2021–2024, same-school outcomes 2014–2024 and their three ordered historical slots, spanning 2011–2024. All 2025 examples, including their histories, are excluded before constructing requests.

## Initial inventory

| Item | Count |
| --- | ---: |
| Development transfer examples | 1,207 |
| Same-school examples | 17,860 |
| Unique player/school/seasons with a known school | 33,491 |
| Unique school/seasons | 1,914 |
| Historical slots with unresolved school identity | 17,639 |
| Accepted GP labels | 0 |
| Additional CFBD schedule requests identified | 24 |
| CFBD requests made | 0 |

The 1,914 school/season reports are a **lower-bound collection estimate if one sufficient report exists for each group**, compared with 33,491 individual records. Discovery, postseason reconciliation, missing reports and independent validation add requests. No official URL is guessed from a school name. Histories lacking school identity stay in a separate review table, including those without production; roster/stat absence does not establish nonparticipation.

Cached CFBD schedules cover only 2021–2024 regular seasons. The 24 missing schedule snapshots comprise ten earlier regular seasons (2011–2020) and fourteen postseason seasons (2011–2024). These are schedule requests, not participation evidence or a complete data budget. Check current account usage before fetching against the shared 3,000-call monthly project ceiling. The earlier recorded quota balance is not treated as current usage.

Coverage is counted by source season, position, cohort, history/outcome role and production-label status. Counts of example slots and unique player/school/seasons are reported separately. Multi-school seasons remain separate school-specific requests. Candidate game rows retain completed status, FCS classifications and original provider season type without a 12-game cap. The provider's `regular` set is **unreviewed**, not an accepted numerator horizon. Championships, canceled/rescheduled games, postseason, shortened 2020 schedules and schools absent from the FBS schedule still need adjudication. No accepted game-ID set is frozen yet.

The original dataset is label-qualified: its review table contains **12,902 occurrences of `unknown_target_pair`** among pre-2025 exclusions, sometimes alongside other reasons. That is an exclusion-reason count, not 12,902 verified nonparticipants. This inventory preserves the existing cohort and reports exclusions; expanding it requires a documented dataset revision. It cannot establish unconditional availability coverage.

## Official source feasibility probes

Five public official pages were saved with original HTML, requested/effective URLs, HTTP status, UTC retrieval timestamps and SHA-256 hashes under `data/raw/regular_season_participation/source_probe_v1/`. The separately inspected candidate rows and source metadata are in `outputs/regular_season_participation/source_probe_v1.json`; this is an investigation artifact, not an accepted-label table or a production collector.

| Official source | Season-wide participation rows found |
| --- | ---: |
| [Kansas State 2011](https://www.kstatesports.com/sports/football/stats/2011) | 80 |
| [Kansas State 2020](https://www.kstatesports.com/sports/football/stats/2020) | 91 |
| [Kansas State 2021](https://www.kstatesports.com/sports/football/stats/2021) | 88 |
| [Kansas State 2023](https://www.kstatesports.com/sports/football/stats/2023) | 96 |
| [Ohio State 2023](https://ohiostatebuckeyes.com/sports/football/stats/2023) | 86 |

These five snapshots contain 441 candidate participation rows. Their embedded `statsSeason.cumulativeStats` payload includes `gameByGameStats.playerGameByGameStats` with school-specific roster IDs/URLs and games played. Despite its name, that list supplies aggregate GP, not verified per-game appearances. Player IDs must be explicitly crosswalked to the original CFBD identities. School-specific IDs are not interchangeable with CFBD/ESPN IDs.

Kansas State's [2021 table](https://www.kstatesports.com/sports/football/stats/2021) reports six appearances for Will Howard, agreeing with the previously recorded spring-prospectus claim and differing from ESPN's five. The page's team results include the January 2022 LSU bowl. This corroborates a source disagreement but does not resolve Howard's regular-season GP: exact identity and excluded-game participation still need verification. The two Kansas State publications also should not automatically count as independent validation of each other.

The 2011 archive and shortened 2020 season demonstrate historical availability for one school, not coverage across all 1,914 school/seasons. The preferred next collection method is an audited official school/season participation report, followed by individual game participation evidence where needed to reconcile the exact horizon. A general collector and school-domain registry have not been implemented. The snapshot probes establish feasibility without promoting official full-season GP directly to regular-season labels.

## Artifacts and remaining gate

The inventory output directory contains:

- `participation_inventory.jsonl`: stable original player ID, original names, school, season, all example uses, production values/masks and source references, candidate full-season GP claims and ESPN identity snapshots, and unverified GP decisions. Both historical `YEAR_ID.json` and rate-target `stats_YEAR_ID.json` cache names are inspected; repeated ESPN claims do not count as independent verification.
- `unresolved_history.jsonl`: every unresolved historical slot and its original missing/identity reason; no invented school or zero participation.
- `school_seasons.jsonl`: grouped player requests, candidate games and completed provider game-ID sets, classification-review reasons and empty accepted horizon fields.
- `schedule_requests.jsonl`: exact cached/missing CFBD schedule URLs and paths for the required seasons.
- `sources.json`: hashed cache snapshots with original URLs and retrieval times.
- `report.json`: coverage, original exclusion reasons, known conflict review/hash, request estimates, input/output hashes and false audit gates.

Cached ESPN claims remain rejected for regular-season labeling even when GP is positive or agrees with another ESPN field. Known conflicts are retained with their prior resolution and an explicitly unresolved regular-season decision. Verified production zeros retain their own bookkeeping; neither absent stats nor those zeros imply GP=0. No accepted-label hash exists because no participation label has passed review.

Before R1 can pass, freeze a stratified sample procedure and required size, discrepancy/coverage thresholds and conflict resolution **before inspecting candidate model errors**. Then establish school/athlete crosswalks, reconcile source horizons with the original numerator game sets, independently validate participation (including low-GP, nonproducers, high-GP, postseason teams and historical seasons), and check sufficient nondegenerate support in all required folds/positions. Missing or contradictory evidence remains unknown. R2 and model reruns remain pending.
