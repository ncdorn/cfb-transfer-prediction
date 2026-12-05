# Stage 2: reserved players' pre-cutoff histories

Completed December 2, 2026 within the existing supported-source rules. **The history-only input artifact is published and verified. The 2025 outcome labels and test performance remain sealed.** No model training, inference or scoring was run. Remaining unavailable/ambiguous histories are explicitly masked, not asserted to be complete.

This implements Stage 2 of the [finalization plan](regular_season_rate_finalization.md). The [final contract](../config/reserved_history_final.json) and [audit runner](../scripts/audit_reserved_histories.py) pin the original rates-v2 manifest, labels-v3 table, participation rules, exhaustive validation population, recovered source cache and separately reviewed name correction. The original development data, labels, model selections and compute ledger are unchanged. No same-school pretraining expansion or Stage 3 experiment was run.

## Scope and results

All **592 reserved transfers** and their **1,776 calendar history slots** are retained. Source seasons are **2022–2024**, before the August 1, 2025 cutoff. Postseason boxes from those seasons reconcile and exclude postseason appearances; they do not become predictor inputs. All required CFBD snapshots were cached, so this work made **zero CFBD API calls**.

| History measure | Original rates-v2 | Audited history artifact |
| --- | ---: | ---: |
| Accepted history GP slots | 813 | **970** |
| Complete count/yard rate pairs | 740 | **823** |
| Accepted GP, offset −3 | 179 | 183 |
| Accepted GP, offset −2 | 320 | 351 |
| Accepted GP, offset −1 | 314 | **436** |
| Players with no accepted history GP | 210 | **94** |
| Players with three accepted history GP slots | 116 | 136 |

There are **157 newly accepted player/school/seasons**, and all **813 previously accepted GP values are preserved**. All original historical production values, observation masks, school identities, calendar offsets and source references remain unchanged; only audited historical GP and its derived rates/masks are updated. All 592 outcome totals, GP and rates remain null/masked in source, flat and sequence views.

The raw-source audit reproduced all 1,776 original history slots using the existing Phase 1 `history_for` function and original 2022–2024 roster/regular-season stat hashes. Of 1,399 verified school/player/season requests, 326 had not been inventoried before this work. The 377 unresolved identity slots comprise **362 missing-roster cases and 15 stat-name disagreements**. They remain masked; missing roster evidence does not certify pre-career padding.

Accepted GP by position (accepted slots / all calendar slots): QB **187/336**, RB **193/330**, WR **430/774**, TE **160/336**. Accepted evidence tiers are 917 game-level, 29 season-minus-verified-postseason and 24 season-without-postseason. The full report retains position/year/offset/status/tier coverage and GP-history depths (0/1/2/3 slots: 94/162/200/136 players).

## Validation and unresolved evidence

The validation population was fixed **before new collection** to all **415 inventoried school/seasons**. It is an exhaustive requested audit, not a claim that every source was successfully reconstructed. Its sample hash is identical across all attempts: `398e1100f229bcdea9300c8cd1fd2658a5e13492ef56aee9720c46dd211c1717`.

The unchanged audit requirements pass: **915/916 exact season-versus-game GP agreements (99.89%)**, above the original 98% threshold. Support is 916 total comparisons, 170 GP 1–3, 141 without observed CFBD production, 270 GP ≥12 and 552 postseason-team records. All original support minima pass, with no waiver. Both publications come from the official source's stat files; this checks scope, aggregation and linkage rather than independently establishing the underlying participation flags.

Seven accepted GP=0 histories have complete regular-season participation evidence and no known contradictory official production after checking passing, rushing and receiving. Some production categories are unknown and are not certified zeros. GP=0 rates remain undefined. Publication requires a pinned zero-GP audit covering exactly these records.

The remaining **806 masked GP slots** consist of 377 unverified school identities and 429 unresolved verified-school requests:

| Unresolved verified-school reason | Records |
| --- | ---: |
| Official name unmatched | 137 |
| School/season scope unresolved | 136 |
| Season report unavailable | 62 |
| No registered official source | 46 |
| Platform requires complete game lists | 28 |
| Possible split names require game lists | 13 |
| Identity/numerator contradiction | 3 |
| Identity not corroborated | 2 |
| Season/game GP disagreement | 1 |
| Zero GP requires game-level evidence | 1 |

The sole remaining validation disagreement is **Tyler Johnson, Penn State 2022**: season GP gives one regular-season appearance, while complete box lists give zero. All 25 old-plus-reserved inventoried Penn State records were reviewed; this was the only disagreement. It was not previously accepted and stays unknown, not GP=0. Coverage remains selective; these inputs do not establish unconditional availability or injury forecasts.

## Collection and transport recovery

Historical caches and development artifacts were preserved. The first isolated cache copied **1,976 complete local response pairs**, leaving 11,895 cloud-placeholder/incomplete pairs unread. An initial full APFS clone stalled on placeholders; its partial cache and the first inventory are retained and unused. The active inventory was fixed before network collection.

Season-page collection made 529 new requests (508 HTTP 200, 21 HTTP 404). Of 415 school/seasons, 364 have parseable reports (241 Sidearm Nuxt, 42 classic Sidearm, 81 WMT), nine have no usable report and 42 have no registered source. The full game audit requested **4,476 distinct regular/postseason page URLs**.

The v1 pass stopped at 3,629 successful game pages because the sandbox proxy denied many connections. Its audit passed at 645/647 comparisons but was correctly withheld: 187 prior acceptances could not be freshly verified and one Tulsa record exposed a name-linkage defect. No earlier accepted value was silently substituted for failed fresh evidence.

A scoped public-history probe then succeeded outside the sandbox. The separately recorded [v2 transport recovery](../config/reserved_history_recovery.json) retried cached connection failures using authorized network access, preserving v1 files and the same rate limits. Actual origin HTTP 401/403/404 denials were not retried. Recovery finished with **4,472 HTTP 200 game pages out of 4,476**. Four genuine HTTP 500 pages remain unresolved (Georgia 2022 Auburn/Vanderbilt, Akron 2022 Saint Francis, Jacksonville State 2023 Sam Houston).

The ledgers record **5,604 completed collection requests** across v1/v2, plus one separate successful transport probe and an unknown number of interrupted in-flight requests. One v1 pass was interrupted to resume at the existing collector default of 24 cross-domain workers; per-domain spacing stayed fixed. Five late completed responses were recovered from cache metadata and recent body hashes checked. Source timestamps are UTC and may show December 3 for work done December 2 Pacific time.

One failed-response metadata entry had an unmatched older body without a hash. Its bytes were moved into a hashed quarantine instead of being deleted or accepted as evidence. No original source cache was changed. Remaining source failures are unknown, not manufactured GP labels.

## Exact-name correction

The separately versioned [name adapter](../scripts/history_name_aliases.py) affects four declared player/seasons: Braylon Braxton at Tulsa (2022/2023) and Terion Stewart at Bowling Green (2023/2024). It recognizes an exact full-name component of a combined stat-file name such as `BRAXTON,BRAYLO|BRAXTON,BRAYLON`. Every component must have the identical surname and be a prefix of the matched given name, the full school-season roster must identify exactly one athlete, and no other official player row may collide.

Only matching names in the season participation/production structures are normalized. Raw stat-file fields, display names, uniforms, GP and cached bytes remain intact. The original rules reconstruct participation; no GP is directly overridden. This was **post-discovery data processing**, declared after identifying the discrepancy, not pre-registered processing. The original historical parser files remain unchanged.

The systematic comparison covers **76 old-plus-reserved records across all four affected school/seasons**. It changes only Tulsa 2022, restoring GP=9: the Navy box lists the exact alias with jersey `1B`, while the combined-name season row uses jersey `1`. The frozen matcher missed this ninth appearance, which also contains two pass attempts. The other three affected records keep their GP/status. Thus no historical development label or feature value is revised by this repair.

v3 is offline only. Its declaration pins wrapper/adapter code hashes, and publication requires a hashed audit with exactly the four declared keys and deterministic raw-source replay. No label-gate waiver from labels-v3 is extended to a new training dataset.

## Artifacts and reproduction

All data and outputs below are ignored; source code, configs and this report remain reviewable in Git.

- `data/processed/regular_season_rates/reserved-history-v3/`: verified 592-example source/flat/sequence input artifact and manifest. This contains only reserved **inputs**, with all outcome fields masked; it is not a replacement training dataset. Integrating it into the eventual final runner remains Stage 4 work.
- `data/processed/regular_season_participation/reserved-history-v3/evidence/`: validation declaration/list, inherited recovery ledger, accepted/unknown labels, game classifications, coverage, `zero_gp_audit.jsonl`, `name_alias_audit.jsonl`, `readiness.json`, response inventory and `stage2_summary.json`.
- `data/processed/regular_season_participation/reserved-history-v1/evidence/history_source_audit.json`: all-1,776-slot raw-source reproduction; hash `2519ec3d5ca28fa6909fcdae38bea38dbd74595e2c7a17d089500cfdcdc46ed0`. The v1 quarantine, failed readiness report and school-specific reviews remain preserved there.
- `data/processed/regular_season_participation/reserved-history-v2/evidence/alias_systematic_review.json`: 76-record before/after comparison. Its completed collection ledger pins the separate transport recovery.
- `outputs/regular_season_rates/finalization/stage2_2026_12_02/verification.json`: final verification and unchanged-dataset evidence.

Verify the existing final artifact without network or models:

```sh
.venv/bin/python scripts/audit_reserved_histories.py verify --config config/reserved_history_final.json
.venv/bin/python scripts/audit_reserved_histories.py audit --config config/reserved_history_final.json
.venv/bin/python -m unittest discover -s tests -p test_reserved_histories.py -v
.venv/bin/python -m unittest discover -s tests -p test_history_name_aliases.py -v
```

For a fresh offline rebuild, copy the final config with fresh inventory/evidence/output paths while retaining its pinned cache/ledger and declared name rule. Run `inventory`, `select-validation`, `build`, `audit`, `finalize`, then `verify` with that config. Existing inventories/overlays are never overwritten. Collection commands are prohibited by the final offline-only contract; v1/v2 contracts preserve retrieval history and exhausted retry allowances.

All **42 relevant tests pass** (15 wrapper, four exact-name, 14 participation-label, nine inventory), and the required subagent review found no remaining blocking issue. Live verification reproduced all 592 source/flat/sequence examples, exact masks, derived rates and coverage, and confirmed all original dataset hashes. The broader rate-dataset suite was unavailable: the project environment stalled importing cloud-backed NumPy and the documented temporary environment lacks Torch. No model-dependent result is claimed from those unavailable tests.

The current primary/secondary model choices remain provisional for Stage 3. No 2025 outcome collection, prediction or performance inspection is authorized by this artifact.
