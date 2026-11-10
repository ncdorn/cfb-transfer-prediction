# CFBD API guide for collaborators and coding agents

Run all commands from the repository root. This guide describes retrieval and the 2021–2025 audit. The [Phase 1 contract](phase1_dataset.md) describes the offline dataset builder; no training pipeline is implemented yet. Official endpoint documentation was checked on October 10, 2026. Recheck it when adding endpoints or changing the retrieval scope.

## Read before retrieving

Read [AGENTS.md](../AGENTS.md), the [project outline](cfb_transfer_fit_outline_draft.md), and the [audit findings](phase0_data_audit.md). Reuse `scripts/phase0_audit.py:get_records` for the list-returning endpoints below rather than introducing a second API client or a new dependency. The audit and dataset scripts use Python's standard library; Phase 2 training dependencies are recorded in `pyproject.toml` and `uv.lock`.

CFBD's [getting-started guide](https://api.collegefootballdata.com/getting-started) documents the base URL `https://api.collegefootballdata.com` and the header `Authorization: Bearer <key>`. Use the [current API reference](https://api.collegefootballdata.com/api), not guessed paths or fields. Check [data availability](https://api.collegefootballdata.com/data-availability) before choosing seasons: portal coverage starts in 2021; roster and player-season statistics start in 2004. Supported seasons can still have missing records, and historical responses can be corrected.

## Environment and credentials

```sh
uv sync --locked
uv run python -m unittest discover -s tests -v
```

Have each collaborator obtain their own [CFBD API key](https://collegefootballdata.com/key). The human should supply it through the coding agent's environment or secret configuration. Never paste it into an agent prompt, source code, documentation, or Git. In an interactive bash/zsh terminal, this reads it without echoing it or putting its value into command history:

```sh
read -r -s CFBD_API_KEY
export CFBD_API_KEY
```

Enter the key and press Enter after the first command. Confirm that the coding agent's process inherits the variable; an export in a different terminal does not update an already-running agent. Check presence without printing the value:

```sh
uv run python - <<'PY'
import os
if not os.environ.get("CFBD_API_KEY"):
    raise SystemExit("CFBD_API_KEY is missing from this process")
print("CFBD_API_KEY is available")
PY
```

The scripts do **not** automatically load `.env`. `.env`, data directories, and outputs are ignored by Git, so a clone contains none of the local audit data. Never print the environment, authorization headers, or verbose HTTP traces containing credentials.

## Start with one cohort

```sh
uv run python scripts/phase0_audit.py \
  --portal-year 2024 --origin-year 2023 --outcome-year 2024 \
  --reuse-raw --output outputs/phase0_audit_2024.json
```

On an empty cache this makes eight requests. Inspect the saved responses and summary before expanding the scope. `--reuse-raw` reuses matching cached responses but **still downloads missing ones**; it is not an offline mode. Omitting the flag refreshes the probe's responses and overwrites their existing snapshots.

## Same-school pretraining audit

See [same-school audit findings](same_school_data_audit.md) for the 2014–2024 outcome counts, three-season history coverage, fold overlap, exclusions, and identity/position limitations. With the populated cache, run offline:

```sh
.venv/bin/python scripts/audit_same_school.py
```

The audit reads 2011–2024 rosters, FBS membership, and regular-season passing/rushing/receiving statistics, plus 2021–2024 portal snapshots. A completely empty cache requires 74 data requests; this audit needed 45 new snapshots. It also requires `outputs/phase0_final_check.json` for held-out transfer overlap. To fetch missing snapshots, export `CFBD_API_KEY`, check remaining monthly usage and estimate uncached requests, then add `--fetch-missing`. Requests are sequential, cache reuse is enabled, and failures stop the audit. The script does not load `.env`.

Missing targets remain unknown; the report does not reconcile them against boxes or produce finalized model features. Returned roster positions and stat/roster aliases require review before training.

## Endpoint map for this audit

These parameter combinations match the repository's scripts. Verify additional filters in the official [player](https://api.collegefootballdata.com/api/players), [team](https://api.collegefootballdata.com/api/teams), [stats](https://api.collegefootballdata.com/api/stats), and [game](https://api.collegefootballdata.com/api/games) references.

| Endpoint | Parameters used here | Purpose |
| --- | --- | --- |
| `/player/portal` | `year` | Transfer candidates; portal records have names, not athlete IDs |
| `/teams/fbs` | `year` | FBS membership in the relevant season |
| `/roster` | `year` | Athlete linkage at origin and destination |
| `/stats/player/season` | `year`, `seasonType=regular`, `category=passing/rushing/receiving` | Prior player history and outcome labels |
| `/stats/season` | `year`, `classification=fbs` | Prior-season destination context |
| `/games` | `year`, `seasonType=regular`, `classification=fbs` | Expected schedule for completeness checks |
| `/games/players` | `year`, `team`, `seasonType=regular` | Player game-category totals |
| `/games/teams` | `year`, `team`, `seasonType=regular` | Team totals to reconcile against player totals |

Use exact returned school names and URL-encode parameters through the helper. IDs should be normalized to strings for joins. Do not add guessed pagination: check each operation's contract and limits first. The helper expects a JSON list; endpoints such as `/player/season/overview` return a different shape and require their own explicit handling.

## Reproduce the full audit from a fresh clone

The project has a fixed budget of **3,000 API calls per month**. Check remaining monthly usage and endpoint access before running this section. It can require hundreds of team box-score requests. Start with one worker; raise concurrency only when the account and service permit it. Do not run several agents against the same cache simultaneously.

1. Retrieve the cohort prerequisites for each outcome season. Stop on any failure.

```sh
(for year in 2021 2022 2023 2024 2025; do
  uv run python scripts/phase0_audit.py \
    --portal-year "$year" --origin-year "$((year - 1))" --outcome-year "$year" \
    --reuse-raw --output "outputs/phase0_audit_${year}.json" || exit 1
done)
```

2. Retrieve the regular-season schedules. The probe does not fetch these, but the box-score and final audits require them. This uses the existing helper and its snapshot naming convention:

```sh
uv run python - <<'PY'
import os
from pathlib import Path
from scripts.phase0_audit import get_records

key = os.environ.get("CFBD_API_KEY")
if not key:
    raise SystemExit("CFBD_API_KEY is missing")
for year in range(2021, 2026):
    records = get_records(
        "/games", year, key, Path("data/raw/cfbd"),
        {"seasonType": "regular", "classification": "fbs"}, reuse_raw=True,
    )
    if not records:
        raise ValueError(f"Empty schedule for {year}; investigate before continuing")
    print(f"{year}: {len(records)} schedule records")
PY
```

3. Generate the receiving box-score reports. These read the cohort snapshots and schedules, then fetch any missing destination-team boxes:

```sh
(for year in 2021 2022 2023 2024 2025; do
  uv run python scripts/audit_boxscore_presence.py \
    --year "$year" --reuse-raw --workers 1 || exit 1
done)
```

4. Build the final report:

```sh
uv run python scripts/finalize_phase0_audit.py --workers 1
```

The finalizer reads the previously generated portal, roster, FBS, schedule, and `outputs/boxscore_presence_YEAR.json` files. It also retrieves missing player-season statistics for 2020–2025, team-season statistics for 2020–2024, and QB/RB game boxes. It always enables cache reuse for its API calls. Its default output is `outputs/phase0_final_check.json`.

If either loop stops on an error, investigate and rerun that step before continuing. The finalizer currently hardcodes the years and the receiving-report paths under `outputs/`; changing `--output` does not relocate those inputs. Run from the repository root with the default directories for this workflow. Fresh responses may change the counts recorded in the older audit findings; report discrepancies rather than forcing the old counts.

## Cache, provenance, and request budget

- Treat **3,000 API calls per month** as the total project budget across collaborators and agents, not a separate allowance for each. Before a batch, estimate uncached requests and check remaining usage. Include manual/playground calls and retries in planning; stop if the batch would exceed the remaining budget. Reuse cached snapshots to conserve calls.
- Save responses under `data/raw/cfbd/` and reports under `outputs/`. Each helper snapshot contains `url`, UTC `retrieved_at`, and `records`. Keep raw records separate from transformed features and labels.
- Reuse snapshots during development. Fetch a season/category once and join locally instead of querying once per player. Fetch team boxes only for teams needing validation, as the existing scripts do.
- Review [usage and access](https://api.collegefootballdata.com/usage-and-access) and the account's allowance before a large run. Do not hardcode an assumed free-tier quota or treat the scripts' default four workers as a documented service limit.
- CFBD's usage guide points to the API tiers page for current limits and to the [info operations](https://api.collegefootballdata.com/api/info) for account information and recent shared usage. Playground calls consume usage too; avoid spending requests testing the same query in several clients.
- Before deliberately refreshing data, preserve the old snapshot set in a separate ignored directory. Record the request scope, retrieval timestamps, code commit when available, and hashes of the snapshots used for an experiment. A retrieval date is not proof that a field existed at the prediction cutoff.
- The helper's cache filenames depend on parameter insertion order; use the exact dictionaries shown above and in the scripts. Reordering equivalent parameters can create redundant downloads. Reuse checks the stored URL and list shape, not freshness or every field.
- `saved_records` reads local snapshots directly with less validation than `get_records`. Inspect required fields and types when introducing new data. Fail on malformed records, duplicate joins, or unexpected response shapes rather than silently dropping them.

The cache naming and uneven validation are small future improvements worth considering if retrieval expands. They do not require a second client or a broad rewrite now.

## Failures and empty responses

The current helper has a 90-second request timeout and no automatic retry. HTTP failures, connection failures, invalid JSON, and non-list responses stop the work. Never replace a failed request with `[]` or manufactured zero values.

| Situation | Agent action |
| --- | --- |
| Missing key | Stop and report that `CFBD_API_KEY` is unavailable; never ask for its value in chat |
| HTTP 401 | Verify the environment variable and credential validity without logging the key |
| HTTP 403 or another access denial | Inspect the error and account entitlement; do not assume the dataset is empty |
| HTTP 429 | Stop the batch, inspect quota/rate-limit information and `Retry-After` if supplied; do not repeatedly resubmit |
| HTTP 400/404/422 | Check the official operation, parameter names, season convention, and exact team name |
| Timeout, connection failure, or HTTP 5xx | Report the failed request and resume with cache reuse after the problem is resolved |
| HTTP 204 or empty JSON list | Record no content or no returned records; investigate coverage and filters; do not infer zero production or DNP |
| Missing local prerequisite | Run the preceding retrieval/report step; do not create an empty placeholder |

This table is project handling guidance; consult the current CFBD usage page and actual response for endpoint-specific behavior. If retries are later authorized, make them bounded, respect service headers, and raise an error when exhausted. The list helper currently cannot parse a 204 response; any support must explicitly preserve the no-content status rather than treating it as a valid complete dataset.

## Research rules that the agent must preserve

- Keep portal, origin, and outcome years explicit. Mapping portal year to same-year outcome remains a project convention that requires review.
- Require an unambiguous normalized full-name match at both named schools and the same roster athlete ID. Keep missing, ambiguous, conflicting, and duplicate events visible. Do not invent fuzzy links.
- An absent season-stat row is unknown. Use an explicit observed value or complete, reconciled game-category evidence to establish zero production. No credited box-score stat does not prove the player did not play.
- Keep position-specific passing attempts/yards, carries/yards, and receptions/receiving yards distinct. Do not treat receptions as targets or production counts as snaps/starts.
- Use the proposed August 1, 00:00 UTC cutoff; exclude missing or on/after-cutoff portal dates from a strict cohort. Outcome-season rosters and boxes may validate identities/labels but must not become predictor inputs.
- Portal transfer dates do not establish when the destination became known. Keep `destination_known_by_cutoff` unverified until dated evidence is available; describe the current benchmark as retrospective.
- Keep unknown labels masked and feature missingness explicit. Fit any imputation/scaling on training data only. Follow the Phase 1 rolling validation folds (2023 and 2024), reserve 2025 for the final test, and review repeated athletes across both transfer training and pretraining.

See the [audit findings](phase0_data_audit.md) for the evidence and remaining limitations behind these rules.

## Prompt to give a partner's coding agent

```text
Read AGENTS.md, README.md, docs/cfbd_api_guide.md, and docs/phase0_data_audit.md.
Use the existing standard-library CFBD helper and locked Python environment.
Check only whether CFBD_API_KEY is present; never print or request its value in chat.
Run the local unittest suite, then start with the documented single-cohort probe.
Use cache reuse, explicit season/category filters, and conservative concurrency.
The project has a fixed total budget of 3,000 API calls per month across collaborators
and agents. Before expanding retrieval, report the scope and estimated uncached
request count against the remaining monthly budget; stop if it would exceed that
budget. Follow the fresh-clone prerequisite order.
Do not fabricate records, convert unknown labels to zero, guess athlete links,
or use outcome-season information as pre-cutoff model features.
Fail on core errors and report the failed operation without exposing credentials.
Keep raw data and outputs out of Git. Report commands, request scope, retrieval
metadata, tests, unresolved coverage/linkage issues, and any changes made.
```
