# Phase 0: CFBD data audit

## Status (2026-10-08)

The first live probe covers portal seasons 2021–2025, paired provisionally with each preceding origin season and the same-year outcome season. The unfiltered 2024 season-stat request timed out; the successful probe requested regular-season passing, rushing, and receiving categories separately. Raw responses and machine-readable reports are ignored by Git.

| Portal/outcome year | FBS-to-FBS candidates | Provisional roster ID links | Link rate |
| --- | ---: | ---: | ---: |
| 2021 | 732 | 482 | 65.8% |
| 2022 | 964 | 745 | 77.3% |
| 2023 | 1,217 | 1,006 | 82.7% |
| 2024 | 1,709 | 1,473 | 86.2% |
| 2025 | 2,261 | 1,976 | 87.4% |

Among provisionally linked players, the count with both regular-season ball-opportunity and production stat fields is 339 QBs with pass attempts and passing yards (28/61/69/89/92 by year) and 368 RBs with carries and rushing yards (44/53/63/99/109). Receiving yards appear for 717 WRs and 236 TEs, but the retrieved receiving category has receptions, not targets. Those figures describe **observed stat rows**, not verified participation or zero outcomes. The proposed 2021–2023 training period would contain only 158 QBs and 160 RBs with those paired fields, so a position-specific neural benchmark may need a broader cohort or task definition.

Portal dates mostly fall in the preceding fall/winter and outcome-year spring, which supports the year pairing but does not establish the date on which the destination became known. Some 2021 portal records date back to August 2020. The earliest cohort also has substantial roster-linkage loss: 241 of 732 FBS-to-FBS candidates lacked a unique match at both schools, and nine matched different IDs. These records remain unresolved.

## Missing versus zero: follow-up probe

The receiving season-stat responses include explicit zero values: for example, the 2024 response has 18 `REC` rows with value `0`. Therefore, an absent row must not be converted to zero merely because CFBD omits it. A linked 2024 WR with no receiving row also returned HTTP 204 (no content) from [`/player/season/overview`](https://api.collegefootballdata.com/api/players), leaving participation unverified in this spot check.

For each linked player and target, use three statuses: **observed value** (including an explicit zero), **verified zero production from complete game boxes**, and **unknown**. Infer a zero from an absent season row only when complete game-level category totals reconcile with team totals and the player has no production in that category. [`/games/players`](https://api.collegefootballdata.com/api/games) alone cannot prove that a player did not play. Keep unresolved cases masked from that target and report missingness by position and season. Do not use an outcome-season roster listing as proof of participation.

### Game box-score cross-check

`scripts/audit_boxscore_presence.py` checked every uniquely linked FBS-to-FBS WR/TE transfer with no regular-season `REC` row against the destination's CFBD regular-season player box scores. It saves one sourced response per destination team and an ignored `outputs/boxscore_presence_<year>.json` report. Results:

Each report now attaches the matched player's game box-score records with game ID, category, stat type, raw value, and a path to the sourced response snapshot. These are **outcome observations and audit evidence**, not pre-cutoff model inputs. Do not add them to season totals: that would double count. Aggregate only additive fields for an approved target, and use a validated game total as a replacement when a season value is absent or demonstrably wrong. Keep defensive, return, rushing, and passing categories separate from receiving outcomes, especially for players whose position changed.

| Outcome year | Missing receiving rows | Nonzero game stat recorded | No game box-score stat entry |
| --- | ---: | ---: | ---: |
| 2021 | 19 | 5 | 14 |
| 2022 | 19 | 1 | 18 |
| 2023 | 37 | 8 | 29 |
| 2024 | 49 | 9 | 40 |
| 2025 | 84 | 12 | 72 |
| **Total** | **208** | **35** | **173** |

Of the 35 players with a nonzero game stat, 26 were portal WRs and nine were portal TEs. The credited categories include defensive, return, passing, rushing, and fumble stats. The destination roster position differs from the portal position for 20 of the 208 players; one portal TE appears as an LB on both rosters and has defensive game stats. These position changes need review before defining position-specific outcomes. The 173 players with no box-score stat entry remain **unknown participation**. CFBD's operation returns player box-score statistics, not a complete list of participants; a player can play without a credited box-score statistic. Do not label these 173 as DNP.

Playing without a receiving stat can still mean **zero receiving production**; DNP is not required for that outcome. But a missing *season* row is not a reliable zero indicator. Reconciling receiving game-box totals with the season endpoint across the 169 queried destination team-years found six players with nonzero game receptions and yards but no corresponding season rows (two in 2022, one in 2023, three in 2024). None of the 208 missing-row transfers had a receiving game-box entry.

The script then compared every destination team's player and team box scores with the completed regular-season [`/games`](https://api.collegefootballdata.com/api/games) schedule. It required each scheduled game to have both box scores and the sum of player receptions/yards to match team completions/passing yards. This validates **zero receiving production for 197 of the 208** missing-season-row transfers (131 WR, 66 TE). The other **11 remain unknown** (seven WR, four TE) because a team-game check failed, including one 2022 Akron game with no offensive player categories. The verified zeros describe receiving production, **not** whether the player played. Combining observed season rows and verified game-box zeros yields 848 of 855 linked WRs and 302 of 306 linked TEs with receiving labels; the proposed 2021–2023 training years contain 362 WRs and 104 TEs. The reports retain game and season discrepancies for review.

To resolve the remaining receiving labels, obtain complete and reconciling game statistics or a reliable explicit season value. Keep them masked until then. To resolve playing-time or injury questions, obtain a separate participation or injury source. Run the cross-check for a year with:

```sh
python scripts/audit_boxscore_presence.py --year 2024 --reuse-raw
```

## Working prediction cutoff

Use **August 1 at 00:00 UTC of the outcome year** as a candidate fixed preseason cutoff. At that point, completed prior-season player and team statistics can be considered as candidate inputs, while outcome-season stats and retrospective outcome-season rosters cannot. Exclude portal entries dated on or after the cutoff; the first probe finds no such FBS-to-FBS candidates in 2021, 2023, or 2024, five in 2022, and four in 2025. The portal `transferDate` alone does not establish when a destination was chosen. Confirm destination knowledge from a dated source or mark the preseason task as retrospective and avoid claiming an as-of transfer-decision forecast. Do not use portal ratings or coach/roster changes without checking their availability by the cutoff.

## Injuries and games played

The current documented CFBD API has no dedicated injury-status endpoint in its [player API](https://api.collegefootballdata.com/api/players) or [availability guide](https://api.collegefootballdata.com/data-availability). Its player season overview includes `games`, but the documentation does not define it as every game appearance. In four 2024 WR/TE spot checks, `games` equaled the number of game box scores with a credited player stat (3/3, 3/3, 1/1, and 12/12). This does not verify that zero-stat appearances are included; the overview returned no content for one linked WR without season stats. Do not use this field as an audited games-played denominator yet, and do not infer injury from low production or an absent box-score row.

Keep first-season **season totals** as the primary production targets: they reflect realized availability as well as role and performance. If a reliable participation source is added, report production per verified game played as a secondary outcome, alongside games played and season totals. Team games can normalize for schedule length but cannot isolate injury or playing time. Outcome-season injuries must never be used as pre-cutoff features.

## First probe

The probe makes eight requests for one explicit portal/origin/outcome year combination: [`/player/portal`](https://api.collegefootballdata.com/api/players), [`/teams/fbs` and `/roster`](https://api.collegefootballdata.com/api/teams), and three regular-season categories from [`/stats/player/season`](https://api.collegefootballdata.com/api/stats). It writes each response with its URL and retrieval time under ignored `data/raw/cfbd/`, plus a summary under ignored `outputs/`. CFBD lists portal records for 2021 onward and roster and player-stat records for earlier years in its [availability guide](https://api.collegefootballdata.com/data-availability).

Run an initial season-convention probe with:

```sh
export CFBD_API_KEY='your-key'  # set in the shell; never commit it
python scripts/phase0_audit.py --portal-year 2024 --origin-year 2023 --outcome-year 2024 \
  --output outputs/phase0_audit_2024.json
```

Add `--reuse-raw` to resume from saved responses without spending requests on snapshots already retrieved. A new live retrieval is the default.

The year mapping remains a **hypothesis**, not a confirmed cohort definition. Check transfer dates and sample player histories before treating portal year as the outcome year. The script requires distinct origin and outcome seasons so it cannot silently mix those definitions.

The current linkage rule requires an exact normalized full-name match at both named schools and the same roster player ID in both years. Unmatched, duplicate, and conflicting IDs are listed as unresolved. A portal entry has no player ID, so these links still require review. The output shows portal counts, FBS-to-FBS candidates, provisional roster links, and linked players with any destination stat rows. It inventories both observed category/type row counts and distinct-player counts for each field; neither is coverage for an approved target until participation is checked.

## Final CFBD checks (2026-10-08)

Run `python scripts/finalize_phase0_audit.py` to regenerate the ignored [row-level report](../outputs/phase0_final_check.json). Each row is one FBS-to-FBS portal QB/RB/WR/TE event. It records the provisional player ID, origin and destination, portal and roster positions, transfer date, August 1 cutoff, prior-season player and destination-team fields, outcome values, source-specific label status, an explicit `label_mask`, and a proposed season split. Unresolved identities remain rows with `label_mask=false`; no duplicate linked player/year/destination events were found. Raw CFBD responses retain URL and retrieval time under `data/raw/cfbd/`.

| Portal position | Candidates | Linked | Observed season pair | Verified game-box zero | Unknown linked labels | 2021–23 labeled train |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| QB | 503 | 430 | 339 | 89 | 2 | 190 |
| RB | 493 | 407 | 368 | 39 | 0 | 179 |
| WR | 1,017 | 855 | 717 | 131 | 7 | 362 |
| TE | 353 | 306 | 236 | 66 | 4 | 104 |
| **Total** | **2,366** | **1,998** | **1,660** | **325** | **13** | **835** |

The QB/RB check fetched destination team player and team game boxes for every linked player missing a paired `ATT`/yards or `CAR`/yards season label. It required every completed regular-season game to have both boxes and team passing/rushing totals to match player category totals. This verified 89 QB and 39 RB zero pairs; two QBs remain unknown because one game each has a two-yard disagreement between player and team passing totals. Across 307 observed QB/RB labels on already queried teams, game and season pairs matched. The WR/TE game-box reconciliation found no season/game discrepancy for linked transfers on queried teams.

Linkage is still provisional because the portal response has names but no athlete ID. Of 2,366 candidates, 363 have a missing or ambiguous roster match and five have disagreeing roster IDs. Among linked rows, 77 destination roster positions differ from portal positions; keep the portal position as an input and review these cases before position-specific interpretation. There are 268 athlete IDs appearing in multiple outcome years (553 linked rows); 81 validation rows also have a training-year record for the same player, and 150 test rows have an earlier train/validation record. The temporal split reflects information available by each later cutoff, but report an unseen-player sensitivity analysis.

Prior-season paired player fields are present for 1,532/1,998 linked rows (322 QB, 344 RB, 676 WR, 190 TE); retain a missingness flag rather than filling absent history with zero. Four prior-season destination team fields (`netPassingYards`, `passAttempts`, `rushingYards`, `rushingAttempts`) are complete for 1,978/1,998. The 20 gaps occur mainly when the destination was not an FBS team in the preceding year, plus 2020 programs without a recorded season. Under the proposed 2021–23 training split, 835 rows have labels, and 654 have both paired prior player fields and all four team fields. Mask or impute missing *features* using train-only preprocessing; never use outcome-season rosters or game boxes as inputs.

Only two QB/RB/WR/TE candidates have portal dates on or after August 1, both 2025 WRs; both are linked and must be excluded from the August 1 cohort. This leaves 1,983 linked, labeled, pre-cutoff rows. CFBD's [portal operation](https://github.com/CFBD/cfbd-python/blob/main/docs/PlayersApi.md) and [transfer schema](https://github.com/CFBD/cfbd-python/blob/main/docs/PlayerTransfer.md) document a season, `transferDate`, and destination, but no timestamp for when the destination became known or a historical portal snapshot. Thus **CFBD alone cannot certify a prospective August 1 destination-conditioned benchmark**. The current table supports a clearly labeled retrospective preseason analysis; a strict as-of benchmark requires dated destination evidence for each included transfer. The mapping of portal season to same-year outcome is supported by date ranges and same-ID roster links but remains a working convention rather than an explicit CFBD guarantee.

The original playing-time objective remains unlabelled: CFBD box scores do not establish appearances, snaps, starts, or injury status, and receptions are not targets. The audited first benchmark can use position-specific passing attempts/yards, carries/yards, and receptions/receiving yards with position-specific output heads. Pooling all 835 labeled training rows is possible, but the TE head has 104 rows and effective training size is smaller when requiring complete prior-season fields. Establish simple baselines before a high-capacity neural model.

CFBD's [usage guide](https://api.collegefootballdata.com/usage-and-access) distinguishes authentication failures from entitlement or quota failures. If the probe gets HTTP 401, check that `CFBD_API_KEY` reaches the process; if access is denied despite authentication, inspect the account tier.
