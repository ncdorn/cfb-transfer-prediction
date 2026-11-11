"""Pre-run horizon audit for the usage-feature draft (config/usage_horizon_audit.json).

Checks whether CFBD regular team box totals and /player/usage cover the regular season only or every game.
The sample is chosen from cache metadata and schedules before any usage or player statistic is read.
"""

import argparse
import hashlib
import json
import math
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from phase0_audit import get_records

RAW = Path("data/raw/cfbd")
MANIFEST = Path("data/processed/regular_season_participation/labels-v2/school_seasons.jsonl")
PAIRS = {"QB": ("pass", "passing", "ATT", "pass"), "RB": ("rush", "rushing", "CAR", "rush")}


def load(path):
    saved = json.loads(Path(path).read_text())
    if not isinstance(saved.get("records"), list):
        raise ValueError(f"Invalid snapshot: {path}")
    return saved["records"]


def box_path(year, team):
    return RAW / f"games_teams_{year}_team_{team}_seasonType_regular.json"


def box_ids(year, team):
    return sorted(g["id"] for g in load(box_path(year, team)))


def completed_games(year, kind, team=None):
    games = [g for g in load(RAW / f"games_{year}_seasonType_{kind}_classification_fbs.json") if g["completed"]]
    return games if team is None else [g for g in games if team in (g["homeTeam"], g["awayTeam"])]


def stats_season(year):
    out = {}
    for r in load(RAW / f"stats_season_{year}_classification_fbs.json"):
        out.setdefault(r["team"], {})[r["statName"]] = r["statValue"]
    return out


def select(config):
    candidates = []
    for year in config["years"]:
        post = {t for g in completed_games(year, "postseason") for t in (g["homeTeam"], g["awayTeam"])}
        season = stats_season(year)
        for team in sorted(post):
            if box_path(year, team).exists() and team in season:
                candidates.append((year, team))
    candidates.sort(key=lambda yt: hashlib.sha256(f"{yt[0]}|{yt[1]}".encode()).hexdigest())
    if len(candidates) < config["sample"]["size"]:
        raise ValueError(f"Only {len(candidates)} candidate school-seasons")
    return candidates[: config["sample"]["size"]], len(candidates)


def box_totals(year, team):
    games, totals = 0, Counter()
    for game in load(box_path(year, team)):
        lines = [t for t in game["teams"] if t["team"] == team]
        if len(lines) != 1:
            raise ValueError(f"{year} {team} game {game['id']}: {len(lines)} box lines")
        stats = {s["category"]: s["stat"] for s in lines[0]["stats"]}
        completions, attempts = stats["completionAttempts"].split("-")
        totals["pass"] += int(attempts)
        totals["rush"] += int(stats["rushingAttempts"])
        games += 1
    return games, totals


def manifest_regular():
    counts = {}
    for line in MANIFEST.read_text().splitlines():
        row = json.loads(line)
        counts[(row["season"], row["school"])] = (row["status"], sum(g.get("kind") == "regular" for g in row["games"]))
    return counts


def player_counts(year, category, stat_type, season_type):
    out = {}
    for r in load(RAW / f"stats_player_season_{year}_seasonType_{season_type}_category_{category}.json"):
        if r["statType"] == stat_type:
            key = (str(r["playerId"]), r["team"])
            if key in out:
                raise ValueError(f"Duplicate {season_type} {category} row: {year} {key}")
            out[key] = float(r["stat"])
    return out


def compare(value, reg, extra, team_regular, team_full):
    """One usage pair under the frozen rules; returns shares, discriminating flag and closer horizon."""
    share_reg, share_full = reg / team_regular, (reg + extra) / team_full
    row = {"share_regular": share_reg, "share_full": share_full,
           "discriminating": bool(reg >= 20 and share_reg > 0 and abs(share_full / share_reg - 1) >= 0.10)}
    if row["discriminating"]:
        if value <= 0:
            raise ValueError(f"Discriminating pair with nonpositive usage {value}")
        d_reg, d_full = abs(math.log(value / share_reg)), abs(math.log(value / share_full))
        row["closer"] = "regular" if d_reg < d_full else "full" if d_full < d_reg else "tie"
    return row


def median(values):
    values = sorted(values)
    if not values:
        return None
    mid = len(values) // 2
    return values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2


def post_hoc(pairs):
    """Descriptive summaries computed after the frozen verdict; never part of it."""
    ok = [p for p in pairs if "skipped" not in p and p["regular_count"] >= 20]
    out = {"note": "post hoc, descriptive only; not part of the frozen verdict", "pairs_regular_count_ge_20": len(ok),
           "median_share_gap": median(abs(p["share_full"] / p["share_regular"] - 1) for p in ok)}
    for pos in sorted({p["position"] for p in ok}):
        q = [p for p in ok if p["position"] == pos]
        out[pos] = {"n": len(q), "median_usage_over_share_regular": median(p["usage"] / p["share_regular"] for p in q),
                    "median_abs_log_regular": median(abs(math.log(p["usage"] / p["share_regular"])) for p in q),
                    "median_abs_log_full": median(abs(math.log(p["usage"] / p["share_full"])) for p in q)}
    out["skipped_postseason_only"] = [
        {k: p[k] for k in ("year", "team", "player", "position", "usage", "postseason_count")}
        for p in pairs if "skipped" in p and p["usage"] > 0 and p["postseason_count"] > 0]
    return out


def verdict(closer):
    """closer holds one entry per discriminating pair: 'regular', 'full' or 'tie'."""
    n = len(closer)
    regular, full = closer.count("regular"), closer.count("full")
    if n >= 10 and regular >= 0.75 * n:
        return "regular"
    if n >= 10 and full >= 0.75 * n:
        return "full"
    return "undetermined"


def fetch(config, key):
    usage_years = range(2011, 2025)
    for year in usage_years:
        get_records("/player/usage", year, key, RAW, reuse_raw=True)
    for year in config["years"]:
        for category in ("passing", "rushing"):
            get_records("/stats/player/season", year, key, RAW,
                        {"seasonType": "postseason", "category": category}, reuse_raw=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/usage_horizon_audit.json")
    parser.add_argument("--fetch-missing", action="store_true")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    if config["status"] != "frozen":
        raise ValueError("Audit config is not frozen")
    sample, n_candidates = select(config)
    if args.fetch_missing:
        key = os.environ.get("CFBD_API_KEY")
        if not key:
            raise ValueError("CFBD_API_KEY is missing")
        fetch(config, key)

    coverage = {year: len(load(RAW / f"player_usage_{year}.json")) for year in range(2011, 2025)}
    manifest = manifest_regular()
    teams, pairs = [], []
    for year, team in sample:
        box_games, box = box_totals(year, team)
        season = stats_season(year)[team]
        regular_sched = len(completed_games(year, "regular", team))
        post_sched = len(completed_games(year, "postseason", team))
        status, manifest_games = manifest.get((year, team), ("absent", None))
        teams.append({
            "year": year, "team": team, "box_games": box_games, "regular_schedule_games": regular_sched,
            "postseason_schedule_games": post_sched, "stats_season_games": season["games"],
            "manifest_status": status, "manifest_regular_games": manifest_games,
            "box_matches_regular_schedule": box_games == regular_sched,
            "box_ids_match_regular_schedule": box_ids(year, team) == sorted(
                g["id"] for g in completed_games(year, "regular", team)),
            "stats_season_matches_all_games": season["games"] == regular_sched + post_sched,
            "pass_attempts": {"box_regular": box["pass"], "stats_season": season["passAttempts"]},
            "rush_attempts": {"box_regular": box["rush"], "stats_season": season["rushingAttempts"]}})
        full_team = {"pass": season["passAttempts"], "rush": season["rushingAttempts"]}
        usage = [u for u in load(RAW / f"player_usage_{year}.json") if u["team"] == team]
        ids = Counter(str(u["id"]) for u in usage)
        if max(ids.values(), default=0) > 1:
            raise ValueError(f"Duplicate usage rows for {year} {team}: {[i for i, c in ids.items() if c > 1]}")
        for position, (field, category, stat_type, team_key) in PAIRS.items():
            regular = player_counts(year, category, stat_type, "regular")
            post = player_counts(year, category, stat_type, "postseason")
            if not any(t == team for _, t in post):
                raise ValueError(f"{year} {team} has no postseason {category} rows; a zero cannot be assumed")
            for u in usage:
                if u["position"] != position:
                    continue
                key, value = (str(u["id"]), team), u["usage"][field]
                base = {"year": year, "team": team, "player": u["name"], "position": position, "usage": value}
                if value is None:
                    pairs.append({**base, "skipped": f"usage.{field} is null"})
                    continue
                extra = post.get(key, 0.0)  # the team has postseason rows, so an absent player had no attempts
                if key not in regular:
                    pairs.append({**base, "postseason_count": extra, "skipped": "no regular-season stat row"})
                    continue
                reg = regular[key]
                pairs.append({**base, "regular_count": reg, "postseason_count": extra,
                              **compare(value, reg, extra, box[team_key], full_team[team_key])})

    closer = [p["closer"] for p in pairs if p.get("discriminating")]
    report = {
        "config": args.config, "config_sha256": hashlib.sha256(Path(args.config).read_bytes()).hexdigest(),
        "generated_at": datetime.now(timezone.utc).isoformat(), "candidates": n_candidates,
        "sample": [{"year": y, "team": t} for y, t in sample], "usage_rows_by_year": coverage,
        "teams": teams,
        "team_summary": {
            "box_matches_regular_schedule": sum(t["box_matches_regular_schedule"] for t in teams),
            "box_ids_match_regular_schedule": sum(t["box_ids_match_regular_schedule"] for t in teams),
            "stats_season_matches_all_games": sum(t["stats_season_matches_all_games"] for t in teams),
            "n": len(teams)},
        "pairs": pairs,
        "player_summary": {"pairs": sum("skipped" not in p for p in pairs),
                           "skipped": sum("skipped" in p for p in pairs),
                           "discriminating": len(closer), "closer": dict(Counter(closer))},
        "verdict": verdict(closer), "post_hoc": post_hoc(pairs)}
    out = Path(config["output"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("candidates", "usage_rows_by_year", "team_summary",
                                             "player_summary", "verdict", "post_hoc")}, indent=2))


if __name__ == "__main__":
    main()
