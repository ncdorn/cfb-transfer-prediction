"""Regular-season FBS team totals from CFBD /games/teams week-level box scores (config/regular_season_rates_usage.json).

A school-season is complete only when every completed CFBD seasonType=regular game in the cached schedule has
exactly one box line for that school, no box line falls outside that schedule, and every line carries the
passing and rushing stats (CFBD has a few stub lines with defensive stats only). Incomplete school-seasons
keep no totals; they are never imputed. Box stats are strings; any value that does not parse fails the build.
"""

import argparse
import hashlib
import json
import os
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from phase0_audit import get_records

RAW = Path("data/raw/cfbd")
OUT = Path("data/processed/team_regular_totals/v1")
YEARS = range(2011, 2025)
REQUIRED = ("completionAttempts", "netPassingYards", "rushingAttempts", "rushingYards")
FIELDS = ("games", "pass_attempts", "completions", "net_passing_yards", "rushing_attempts", "rushing_yards")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def schedule(year):
    saved = json.loads((RAW / f"games_{year}_seasonType_regular_classification_fbs.json").read_text())
    return saved["records"]


def week_path(year, week):
    return RAW / f"games_teams_{year}_week_{week}_seasonType_regular_classification_fbs.json"


def fetch(key):
    for year in YEARS:
        for week in sorted({g["week"] for g in schedule(year)}):
            get_records("/games/teams", year, key, RAW,
                        {"week": week, "seasonType": "regular", "classification": "fbs"}, reuse_raw=True)


def line_totals(line):
    stats = {s["category"]: s["stat"] for s in line["stats"]}
    completions, attempts = stats["completionAttempts"].split("-")
    return {"pass_attempts": int(attempts), "completions": int(completions),
            "net_passing_yards": int(stats["netPassingYards"]), "rushing_attempts": int(stats["rushingAttempts"]),
            "rushing_yards": int(stats["rushingYards"])}


def season_totals(year, games, boxes):
    """games: CFBD regular schedule; boxes: week-level box records. Returns one row per FBS school."""
    by_game = {}
    for box in boxes:
        if box["id"] in by_game and by_game[box["id"]] != box:
            raise ValueError(f"{year}: conflicting box records for game {box['id']}")
        by_game[box["id"]] = box
    schools = {g[f"{side}Team"] for g in games for side in ("home", "away") if g[f"{side}Classification"] == "fbs"}
    expected = defaultdict(set)
    for g in games:
        if g["completed"]:
            for side in ("home", "away"):
                expected[g[f"{side}Team"]].add(g["id"])
    seen = defaultdict(list)
    for game_id, box in by_game.items():
        for line in box["teams"]:
            seen[line["team"]].append((game_id, line))
    rows = []
    for school in sorted(schools):
        lines = seen.get(school, [])
        ids = [game_id for game_id, _ in lines]
        problems = []
        if len(ids) != len(set(ids)):
            problems.append("duplicate box line")
        if set(ids) - expected[school]:
            problems.append(f"box outside schedule: {sorted(set(ids) - expected[school])}")
        if expected[school] - set(ids):
            problems.append(f"missing box: {sorted(expected[school] - set(ids))}")
        stubs = [game_id for game_id, line in lines if not set(REQUIRED) <= {s["category"] for s in line["stats"]}]
        if stubs:
            problems.append(f"box line without passing/rushing stats: {sorted(stubs)}")
        row = {"school": school, "season": year, "status": "complete" if not problems else "incomplete",
               "problems": problems, "expected_games": len(expected[school])}
        if not problems:
            totals = defaultdict(int)
            for _, line in lines:
                for k, v in line_totals(line).items():
                    totals[k] += v
            row.update({"games": len(ids), **totals})
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch-missing", action="store_true")
    args = parser.parse_args()
    if args.fetch_missing:
        key = os.environ.get("CFBD_API_KEY")
        if not key:
            raise ValueError("CFBD_API_KEY is missing")
        fetch(key)
    rows, sources = [], {}
    for year in YEARS:
        games = schedule(year)
        boxes = []
        for week in sorted({g["week"] for g in games}):
            path = week_path(year, week)
            if not path.exists():
                raise ValueError(f"Missing snapshot {path}; rerun with --fetch-missing")
            saved = json.loads(path.read_text())
            boxes.extend(saved["records"])
            sources[str(path)] = {"sha256": digest(path), "url": saved["url"], "retrieved_at": saved["retrieved_at"]}
        rows.extend(season_totals(year, games, boxes))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "totals.jsonl", "w") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    by_year = defaultdict(lambda: {"complete": 0, "incomplete": 0})
    for row in rows:
        by_year[row["season"]][row["status"]] += 1
    manifest = {"version": "team-regular-totals-v1", "built_at": datetime.now(timezone.utc).isoformat(),
                "script_sha256": digest(__file__), "horizon": "CFBD seasonType=regular (includes conference championships)",
                "fields": FIELDS, "sources": sources, "totals_sha256": digest(OUT / "totals.jsonl"),
                "coverage": dict(sorted(by_year.items()))}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest["coverage"], indent=1))


if __name__ == "__main__":
    main()
