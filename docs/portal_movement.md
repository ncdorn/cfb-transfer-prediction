# Portal movement by destination and position group

`portal-movement-v2` counts transfer-portal arrivals and departures for every school, position group and portal year 2021–2025. It also joins those counts to each retrospective-v1 transfer example, which gives destination-specific roster-turnover features. It is a standalone derived table keyed by `example_id`. The frozen retrospective-v1 and regular-season-rate datasets, configs and models are unchanged, and no model uses these features yet.

## Source and cutoff

- **Source:** cached CFBD `/player/portal` snapshots (`data/raw/cfbd/player_portal_{year}.json`), loaded offline through the Phase 1 snapshot validator. The manifest records URL, retrieval time and hash.
- **Cutoff:** only entries with `transferDate` strictly before August 1 00:00 UTC of the portal (outcome) year count. This excludes 9 entries in 2022 and 12 in 2025. A missing date fails the build.
- **Limitation:** `transferDate` is the portal-entry date, not the commitment date. CFBD may record destinations after the cutoff, so whether an arrival was known by August 1 is unverified. The same applies to the departure split: a player who committed after the cutoff counts as a known-destination departure. The snapshots were retrieved in October 2026, so withdrawn entries may also have been edited or removed after the cutoff. Like the existing destination context, these features support only the **retrospective preseason benchmark**. Prospective claims need dated commitment evidence.

## Rules

- **Position groups:** QB (QB/DUAL/PRO), RB (RB/APB), WR, TE, OL (OT/IOL/OG/OC), DL (DL/DT/EDGE/WDE/SDE), LB (LB/ILB/OLB), DB (CB/S), ST (K/P/LS), ATH. An unmapped portal position fails the build.
- **One move per player:** records sharing a normalized name and origin within a portal year collapse to one move (6 repeat records removed). Conflicting non-null destinations fail the build. Moves whose records disagree on position group are dropped (2).
- **Re-entries:** entries with origin = destination are not movement and never count (142).
- **Departures** are all portal exits from a school. `departures_destination_unknown` is the subset with no recorded destination. Those players may have withdrawn, left FBS/FCS, or left football. They are reported separately rather than treated as known moves.
- **Arrivals** are portal entries whose destination is the school, from any origin.
- **Known record quirks (counted as recorded):**
  - 8 entries are dated more than a year before their portal season (6 in 2023, 2 in 2024).
  - 18 identical (name, origin, destination) moves appear in two portal years. Each counts once per year.
- **Coverage:** portal transfers only. JUCO, high-school and non-portal moves are absent. A zero means no qualifying portal record, not a verified roster count.

## Outputs (`data/processed/portal_movement/v2`)

| File | Rows | Contents |
| --- | --- | --- |
| `team_counts.jsonl` | 7,661 | `year`, `school`, `position_group`, `arrivals`, `departures`, `departures_destination_unknown` |
| `example_features.jsonl` | 1,799 | Per transfer example: own-group `[arrivals, departures, departures_destination_unknown]` at the destination in the outcome year (`values`), the same minus that year's FBS-wide mean team count for the group (`relative_values`), plus masks, `origin` and `own_entry_reentry` |
| `manifest.json` | — | Config, script/input hashes, sources, dropped counts, FBS group means, per-position summary |

Example `arrivals` excludes the player's own arrival. Each transfer must match exactly one portal entry in its own group at its destination, or the build fails. 2025 rows are computed from pre-cutoff inputs only; their outcomes stay reserved.

Mean own-group values per transfer example:

| Position | Other arrivals | Departures | Departures, destination unknown |
| --- | --- | --- | --- |
| QB | 0.68 | 1.96 | 0.42 |
| RB | 0.84 | 1.91 | 0.48 |
| WR | 2.11 | 3.74 | 0.96 |
| TE | 0.84 | 1.52 | 0.31 |

**Year-relative values (v2).** Raw counts rise every year (mean departures per transfer: 1.71 in 2021, 3.41 in 2025). `relative_values` subtract that year's mean team count for the group over all FBS schools in the CFBD `/teams/fbs` snapshot, where a school with no record counts 0. The means use only pre-cutoff portal entries. v1 had raw counts only and was never used by a model.

## Base-cohort finding

32 retrospective-v1 transfer examples match a portal **re-entry**: the player's portal origin equals his destination, so he never changed schools. Their rows set `own_entry_reentry: true`, and nothing is subtracted from their arrival counts. This affects the frozen base cohort. The [portal ablation](regular_season_rate_portal.md) keeps them, so the cohort stays identical to R3, and reports an exclusion sensitivity.

## Reproduce

```sh
.venv/bin/python scripts/portal_movement.py
.venv/bin/python -m unittest tests.test_portal_movement -v
```
