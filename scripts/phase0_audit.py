"""Probe one CFBD transfer cohort without treating missing statistics as zero."""

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


BASE_URL = "https://api.collegefootballdata.com"
POSITIONS = ("QB", "RB", "WR", "TE")


def get_records(path, year, key, raw_dir, extra_params=None, reuse_raw=False):
    params = {"year": year, **(extra_params or {})}
    url = f"{BASE_URL}{path}?{urlencode(params)}"
    suffix = "_".join(f"{name}_{value}" for name, value in (extra_params or {}).items())
    filename = path.strip("/").replace("/", "_") + f"_{year}" + (f"_{suffix}" if suffix else "") + ".json"
    raw_path = raw_dir / filename
    if reuse_raw and raw_path.exists():
        saved = json.loads(raw_path.read_text())
        if saved["url"] != url or not isinstance(saved["records"], list):
            raise ValueError(f"Invalid raw snapshot: {raw_path}")
        return saved["records"]
    request = Request(url, headers={"Authorization": f"Bearer {key}"})
    try:
        with urlopen(request, timeout=90) as response:
            records = json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f"CFBD {path} year={year} returned HTTP {exc.code}") from exc
    except URLError as exc:
        raise RuntimeError(f"CFBD {path} year={year} request failed: {exc.reason}") from exc
    except TimeoutError as exc:
        raise RuntimeError(f"CFBD {path} year={year} timed out") from exc
    if not isinstance(records, list):
        raise ValueError(f"CFBD {path} year={year} returned a non-list response")
    retrieved_at = datetime.now(timezone.utc).isoformat()
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path.write_text(
        json.dumps({"url": url, "retrieved_at": retrieved_at, "records": records}, indent=2) + "\n"
    )
    return records


def normalized_name(*parts):
    return re.sub(r"[^a-z0-9]", "", " ".join(parts).casefold())


def roster_index(roster):
    index = defaultdict(list)
    for player in roster:
        index[(player["team"], normalized_name(player["firstName"], player["lastName"]))].append(player)
    return index


def analyze(portal, origin_teams, destination_teams, origin_roster, destination_roster, stats):
    origin_index = roster_index(origin_roster)
    destination_index = roster_index(destination_roster)
    stats_by_player = defaultdict(list)
    for stat in stats:
        stats_by_player[(str(stat["playerId"]), stat["team"])].append(stat)

    counts = Counter()
    positions = defaultdict(Counter)
    stat_types = defaultdict(Counter)
    stat_field_players = defaultdict(lambda: defaultdict(set))
    linked_players = defaultdict(set)
    transfer_months = Counter()
    eligibility = Counter()
    unresolved = []
    for entry in portal:
        counts["portal_entries"] += 1
        eligibility[entry.get("eligibility") or "missing"] += 1
        transfer_date = entry.get("transferDate")
        if transfer_date:
            transfer_months[transfer_date[:7]] += 1
        else:
            counts["transfer_date_missing"] += 1
        position = entry.get("position") or "unknown"
        positions[position]["portal_entries"] += 1
        destination = entry.get("destination")
        if not destination:
            counts["no_destination"] += 1
            continue
        counts["destination_recorded"] += 1
        if entry["origin"] not in origin_teams or destination not in destination_teams:
            counts["not_fbs_both_seasons"] += 1
            continue
        counts["fbs_to_fbs_candidates"] += 1
        positions[position]["fbs_to_fbs_candidates"] += 1
        name = normalized_name(entry["firstName"], entry["lastName"])
        origins = origin_index[(entry["origin"], name)]
        destinations = destination_index[(destination, name)]
        if len(origins) != 1 or len(destinations) != 1:
            counts["roster_unresolved"] += 1
            positions[position]["roster_unresolved"] += 1
            unresolved.append({"name": f"{entry['firstName']} {entry['lastName']}",
                               "origin": entry["origin"], "destination": destination,
                               "position": position, "origin_matches": len(origins),
                               "destination_matches": len(destinations)})
            continue
        if str(origins[0]["id"]) != str(destinations[0]["id"]):
            counts["roster_id_disagreement"] += 1
            positions[position]["roster_id_disagreement"] += 1
            unresolved.append({"name": f"{entry['firstName']} {entry['lastName']}",
                               "origin": entry["origin"], "destination": destination,
                               "position": position, "origin_id": origins[0]["id"],
                               "destination_id": destinations[0]["id"]})
            continue
        counts["roster_id_linked"] += 1
        positions[position]["roster_id_linked"] += 1
        player_key = (str(destinations[0]["id"]), destination)
        linked_players[position].add(player_key)
        player_stats = stats_by_player[player_key]
        if player_stats:
            counts["linked_with_stat_rows"] += 1
            positions[position]["linked_with_stat_rows"] += 1
        for stat in player_stats:
            field = f"{stat['category']}:{stat['statType']}"
            stat_types[position][field] += 1
            stat_field_players[position][field].add(player_key)

    return {"counts": dict(counts),
            "positions": {key: dict(value) for key, value in sorted(positions.items())},
            "transfer_months": dict(sorted(transfer_months.items())),
            "eligibility": dict(sorted(eligibility.items())),
            "unique_linked_players": {key: len(value) for key, value in sorted(linked_players.items())},
            "stat_field_player_counts": {
                key: {field: len(players) for field, players in sorted(fields.items())}
                for key, fields in sorted(stat_field_players.items())},
            "stat_type_row_counts": {key: dict(value) for key, value in sorted(stat_types.items())},
            "unresolved": unresolved}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portal-year", type=int, required=True)
    parser.add_argument("--origin-year", type=int, required=True)
    parser.add_argument("--outcome-year", type=int, required=True)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/cfbd"))
    parser.add_argument("--output", type=Path, default=Path("outputs/phase0_audit.json"))
    parser.add_argument("--reuse-raw", action="store_true", help="Reuse matching saved responses")
    args = parser.parse_args()
    if args.origin_year >= args.outcome_year:
        parser.error("origin year must precede outcome year")
    if args.outcome_year > datetime.now(timezone.utc).year:
        parser.error("outcome year cannot be in the future")
    key = os.environ.get("CFBD_API_KEY")
    if not key:
        parser.error("CFBD_API_KEY is missing; export your CFBD API key before running")

    portal = get_records("/player/portal", args.portal_year, key, args.raw_dir,
                         reuse_raw=args.reuse_raw)
    origin_teams = get_records("/teams/fbs", args.origin_year, key, args.raw_dir,
                               reuse_raw=args.reuse_raw)
    destination_teams = get_records("/teams/fbs", args.outcome_year, key, args.raw_dir,
                                    reuse_raw=args.reuse_raw)
    origin_roster = get_records("/roster", args.origin_year, key, args.raw_dir,
                                reuse_raw=args.reuse_raw)
    destination_roster = get_records("/roster", args.outcome_year, key, args.raw_dir,
                                     reuse_raw=args.reuse_raw)
    stats = []
    for category in ("passing", "rushing", "receiving"):
        stats.extend(get_records("/stats/player/season", args.outcome_year, key, args.raw_dir,
                                 {"seasonType": "regular", "category": category}, args.reuse_raw))
    result = analyze(portal, {team["school"] for team in origin_teams},
                     {team["school"] for team in destination_teams},
                     origin_roster, destination_roster, stats)
    result["cohort"] = {"portal_year": args.portal_year, "origin_year": args.origin_year,
                        "outcome_year": args.outcome_year, "positions_of_interest": POSITIONS,
                        "season_type": "regular"}
    result["interpretation"] = (
        "Roster ID linkage is provisional until portal-year convention and player identities are reviewed. "
        "Missing stat rows mean unknown, not zero participation. Stat-type counts are rows, not player coverage."
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Wrote {args.output}; {result['counts'].get('fbs_to_fbs_candidates', 0)} FBS-to-FBS candidates, "
          f"{result['counts'].get('roster_id_linked', 0)} provisional ID links")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, KeyError) as exc:
        print(f"Audit failed: {exc}", file=sys.stderr)
        sys.exit(1)
