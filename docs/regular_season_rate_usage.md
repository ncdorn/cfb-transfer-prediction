# Draft: prior-season usage features (pre-R5)

**Status: draft contract, not frozen, not run.** Drafted November 10, 2026, after R4 and the [per-game endpoint decision](regular_season_rate_plan.md#r5-freeze-the-revised-final-test-contract). The pre-run [horizon audit](#horizon-audit-november-11-2026) is complete. No usage-feature dataset, fit or output exists. The rules are in [`config/regular_season_rates_usage.json`](../config/regular_season_rates_usage.json), which must be frozen before the first fit. 2025 is not evaluated. This is the added-information ablation proposed in [model improvement research §1 and §3](model_improvement_research.md#1-add-exposure-and-relative-team-context).

## Question

Each history slot holds the player's own count, yards and GP. It does not say how much of the team's offense that was. Does adding prior-season workload share lower the frozen score S?

## Arms

| Arm | Added per history slot | Role |
| --- | --- | --- |
| baseline | nothing; refit through the new runner with the new fields absent, and reported against R3 for an exact match per family | reference |
| share | `count_share`, `yards_share`, each with a mask | decision |
| cfbd_usage | the eight CFBD `/player/usage` fractions, each with a mask | descriptive; never adopted |

**Share arm.** Numerator: the slot's existing regular-season count and yards, unchanged. Denominator: the slot school's regular-season team totals, summed from CFBD `/games/teams` with `seasonType=regular`. That is the same horizon as the numerator, including conference championships and excluding bowls and playoffs.

| Position | count_share | yards_share |
| --- | --- | --- |
| QB | attempts / team pass attempts | passing yards / team `netPassingYards` |
| RB | carries / team `rushingAttempts` | rushing yards / team `rushingYards` |
| WR, TE | receptions / team completions | receiving yards / team `netPassingYards` |

Team attempts and completions come from the box score's `completionAttempts` string ("C-A"), and any value that doesn't parse fails the build. CFBD team rushing attempts include QB carries and sacks, so the RB share is a share of team rushing, not of RB carries.

A share is present only when all of these hold; otherwise it is masked, never imputed:
- the slot is roster-verified and the player total is observed;
- every completed CFBD `seasonType=regular` game for that school-season (the cached `games_{year}_seasonType_regular_classification_fbs.json` schedule, as in Phase 1's game validation) has exactly one team box line, and no box line falls outside that schedule. The R1 manifest (`school_seasons.jsonl`) is only a cross-check on its `kind=regular` rows, because many manifest school-seasons have empty or partial game lists for reasons unrelated to the CFBD horizon;
- the denominator is positive.

**CFBD usage arm.** `/player/usage` gives one season-level row per player: the share of team plays where the player is credited as passer, rusher or target (`overall`, `pass`, `rush`, the three downs, `standardDowns`, `passingDowns`), with `excludeGarbageTime` unset (CFBD's default, false); the cached files were fetched that way. It is not snap counts. It cannot be adopted because:
- the endpoint has no season-type filter, the [horizon audit](#horizon-audit-november-11-2026) could not show it excludes postseason plays, and the [plan](regular_season_rate_plan.md#r2-freeze-a-shared-regular-season-rate-dataset-and-executable-configs) excludes postseason features from the primary benchmark;
- coverage starts in 2013, so 2011–2012 pretraining slots are masked;
- its values are not box-score shares (see the audit), so its meaning per position needs its own check.

**Probe, November 10, 2026** (`https://api.collegefootballdata.com/player/usage?year={year}&team=Alabama`; responses not cached):

| Year | Rows |
| --- | ---: |
| 2011 | 0 |
| 2012 | 0 |
| 2013 | 22 |
| 2014 | 22 |
| 2024 | 25 (QB 4, RB 7, WR 9, TE 5; `overall` sums to about 1.8 because a pass credits both passer and target) |

Join usage rows by CFBD player ID, slot school and season. An unmatched slot is masked. Fail on duplicates. **Open before freezing:** the cached usage files have 20–78 duplicate (ID, team) keys a season (2013–2024), some with different values, so a duplicate policy must be set before this arm can be built.

## Data and cutoff

- **Sources:**
  - `/games/teams` with `seasonType=regular` and `classification=fbs`, one call per regular-season week for 2011–2024. The cached schedules give 214 weeks. The existing team-level `games_teams_*` caches are cross-checked, not skipped. Slots at schools without a complete FBS box set (for example FCS schools) are masked and counted in coverage.
  - `/player/usage` for 2011–2024 is already cached (14 year-level calls, November 11, 2026).
  - All of it counts against the project's 3,000-call monthly budget. Check remaining usage first.
- **Cutoff:** every slot season ends before its example's August 1 cutoff; the existing `history_slot` check stays. No outcome-season data are read. Data are fetched today, so later CFBD stat corrections are included, as with every other CFBD input.
- **Dataset:** `regular-season-rates-usage-v1`, built from `rates-v1` (labels-v2, same folds, partitions, cohorts and scales). One dataset carries both field groups after the existing five per slot. Each arm selects its own group, and baseline selects neither. Transfer and same-school inputs get the same fields, so scratch and pretrained comparisons stay matched.

## Evaluation and decision

- **Primary:** the frozen S on the R3 held-out cohort. Evaluation does not change.
- **Decision variants:** `boosted_tree_h3_destination` (the R4 champion) and `gru_pretrained_h3_destination`. Every other R3-selected rate variant is reported but never adopted.
- **Adoption:** the share arm replaces baseline for a decision variant only if all three hold:
  - its S is lower;
  - both the athlete and destination 95% intervals exclude zero;
  - the difference has the same sign in 2023 and 2024.

  The R4 champion stays unless an adopted variant then has the lowest S among the R4 suite (R4 selection-record scores, totals controls excluded). The result is reported alongside the R4 champion.
- **Coverage:** report share and usage mask rates by year, position, cohort and slot offset.
- **Reference check:** report whether the baseline refit reproduces R3 exactly per family, and if not, its difference from R3.
- **Bias:** R3 chose each configuration for the baseline inputs on these same held-out rows, so the comparison is biased toward baseline. The intervals also exclude seed, selection and tuning uncertainty.

## Before running

- ~~Audit the horizon before freezing.~~ Done; see below.
- Freeze the config: set its status, record its hash, and pin `prior_run` to the latest complete ledger run.
- Add tests that:
  - the builder with the new fields dropped reproduces `rates-v1` exactly;
  - an incomplete box set masks the share;
  - duplicate usage or box rows fail;
  - no slot reads outcome-season data.
- After fitting, reload every new transfer checkpoint and check its arm and duration. Hash-check the retrained pretraining checkpoints and link them to their fine-tunes.
- Estimate compute for all three arms, baseline refit included, with a 2× margin from the R3 pilot. Fail if it exceeds the remaining development budget.

## Horizon audit (November 11, 2026)

Rules were frozen in [`config/usage_horizon_audit.json`](../config/usage_horizon_audit.json) before any usage season file or postseason player statistic was fetched. Script: [`scripts/audit_usage_horizon.py`](../scripts/audit_usage_horizon.py). Report: `outputs/usage_horizon_audit/report.json` (git-ignored). It used 22 CFBD calls: `/player/usage` for 2011–2024, plus postseason passing and rushing player stats for 2021–2024.

**Sample.** There were 96 candidate school-seasons from 2021–2024: each had a cached team-level regular box file, a completed postseason game and a `/stats/season` row. The first 20 by sha256 of `{year}|{team}` were used. Each had 12–13 regular games and one postseason game.

**Team totals: the share arm's horizon is confirmed on this sample.**
- The regular box lines matched the completed CFBD regular schedule in 20 of 20 school-seasons, by game count (the frozen check) and by game-ID set (added after review).
- `/stats/season` games equaled regular plus postseason games in 20 of 20. It covers every game, so it must not be the share denominator.
- The R1 manifest's `kind=regular` count matched in 18 of 20. The 2 misses are `season_report_unavailable`, which supports using the CFBD schedule rather than the manifest for completeness.

**Usage coverage is confirmed at year level.**

| Years | Rows per season |
| --- | --- |
| 2011–2012 | 0 |
| 2013–2024 | 2,400 (2020) to 5,040 (2022) |

**Usage horizon: undetermined.** The test compared QB `usage.pass` and RB `usage.rush` with the player's share of team attempts or carries, computed two ways: regular season only, and all games.
- There were 136 player pairs; 9 usage rows had no regular-season stat row and were skipped.
- Only 6 pairs were discriminating, below the frozen minimum of 10. Five were closer to the all-games share and one was closer to the regular-season share.

The 5/1 split carries no horizon information. In all 6 pairs, usage exceeded both shares, so "closer" simply picked the larger share.

**Post hoc, descriptive, not part of the frozen verdict** (the `post_hoc` block of the report):
- **Usage very likely includes the postseason.** Five skipped QBs had positive `usage.pass`, no regular-season passing row and postseason attempts:
  - Cooper Legas, Utah State 2021: usage 0.41, 20 bowl attempts;
  - Henry Hesson, Miami (OH) 2023: 0.833, 8 attempts;
  - three others: 2 attempts each.

  A regular-season-only endpoint would give them zero. This strongly suggests `/player/usage` covers every game.
- **Usage is not a share of all team plays.** Among the 99 pairs with at least 20 regular-season attempts or carries, the median of usage ÷ regular-season box share was 1.35 for QBs and 1.27 for RBs. The median |log| gap was 0.30 or 0.29 for QBs and 0.24 for RBs, under either horizon.
  - Starters who played every game matched almost exactly, for example 0.992 against 0.994.
  - The large ratios came from players who missed games, for example 0.958 against 0.719.
  - So usage looks like a share of team plays in the games the player appeared in. That is a hypothesis, not checked against per-game data.
- **The horizons barely differ.** The median gap between the two horizons' shares was 5.5%, below the 10% discriminating threshold. That is why few pairs qualified.

**Consequences.**
- The share arm proceeds as drafted.
- The usage arm stays descriptive-only. It cannot be promoted under this contract: it very likely includes postseason plays, and its denominator differs from box-score team totals.
- `config/usage_horizon_audit.json` is not committed. Its freeze before fetching rests on its `declared` field and the report's `config_sha256`.
