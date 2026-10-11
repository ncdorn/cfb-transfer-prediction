"""Check whether linked transfers with no receiving season row appear in game box scores."""

import argparse
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal, InvalidOperation
from pathlib import Path

from phase0_audit import get_records, normalized_name, roster_index


def saved_records(raw_dir, path, year, extra_params=None):
    suffix = "_".join(f"{name}_{value}" for name, value in (extra_params or {}).items())
    filename = path.strip("/").replace("/", "_") + f"_{year}" + (f"_{suffix}" if suffix else "") + ".json"
    snapshot = json.loads((raw_dir / filename).read_text())
    return snapshot["records"]


def missing_receivers(raw_dir, year):
    portal = saved_records(raw_dir, "/player/portal", year)
    origin_roster = roster_index(saved_records(raw_dir, "/roster", year - 1))
    destination_roster = roster_index(saved_records(raw_dir, "/roster", year))
    origin_teams = {team["school"] for team in saved_records(raw_dir, "/teams/fbs", year - 1)}
    destination_teams = {team["school"] for team in saved_records(raw_dir, "/teams/fbs", year)}
    receiving = saved_records(raw_dir, "/stats/player/season", year,
                              {"seasonType": "regular", "category": "receiving"})
    with_receptions = {(str(row["playerId"]), row["team"]) for row in receiving
                       if row["statType"] == "REC"}
    missing = {}
    for entry in portal:
        if entry["position"] not in ("WR", "TE") or entry.get("destination") not in destination_teams:
            continue
        if entry["origin"] not in origin_teams:
            continue
        name = normalized_name(entry["firstName"], entry["lastName"])
        origins = origin_roster[(entry["origin"], name)]
        destinations = destination_roster[(entry["destination"], name)]
        if len(origins) != 1 or len(destinations) != 1:
            continue
        player = destinations[0]
        player_id = str(player["id"])
        if str(origins[0]["id"]) != player_id or (player_id, entry["destination"]) in with_receptions:
            continue
        missing[(player_id, entry["destination"])] = {
            "player_id": player_id,
            "destination": entry["destination"],
            "portal_position": entry["position"],
            "destination_roster_position": player.get("position"),
        }
    return list(missing.values())


def has_nonzero_value(value):
    try:
        return any(Decimal(part) != 0 for part in str(value).split("/"))
    except InvalidOperation:
        return False


def boxscore_evidence(player, games):
    listed_games = set()
    nonzero_games = set()
    listed_categories = set()
    game_stat_records = []
    has_receiving_entry = False
    team_games = set()
    receiving_games = set()
    for game in games:
        for team in game["teams"]:
            if team["team"] != player["destination"]:
                continue
            team_games.add(game["id"])
            for category in team["categories"]:
                if category["name"] == "receiving":
                    receiving_games.add(game["id"])
                for stat_type in category["types"]:
                    for athlete in stat_type["athletes"]:
                        if str(athlete["id"]) != player["player_id"]:
                            continue
                        listed_games.add(game["id"])
                        listed_categories.add(category["name"])
                        game_stat_records.append({"game_id": game["id"],
                                                  "category": category["name"],
                                                  "stat_type": stat_type["name"],
                                                  "stat": athlete["stat"]})
                        if category["name"] == "receiving" and stat_type["name"] in ("REC", "YDS"):
                            has_receiving_entry = True
                        if has_nonzero_value(athlete["stat"]):
                            nonzero_games.add(game["id"])
    if nonzero_games:
        status = "confirmed_stat_activity"
    elif listed_games:
        status = "listed_zero_only_unknown_participation"
    else:
        status = "not_listed_unknown_participation"
    return {
        **player,
        "team_boxscore_games": len(team_games),
        "games_with_receiving_category": len(receiving_games),
        "games_listed_with_any_stat": len(listed_games),
        "games_listed_with_nonzero_stat": len(nonzero_games),
        "listed_categories": sorted(listed_categories),
        "game_stat_records": game_stat_records,
        "has_receiving_entry": has_receiving_entry,
        "status": status,
    }


def verify_team_receiving(schedule, player_games, team_games, team_name):
    scheduled = {game["id"] for game in schedule
                 if game["completed"] and team_name in (game["homeTeam"], game["awayTeam"])}
    player_by_id = {game["id"]: game for game in player_games}
    team_by_id = {game["id"]: game for game in team_games}
    issues = []
    for source_name, available in (("player_box", set(player_by_id)), ("team_box", set(team_by_id))):
        for game_id in sorted(scheduled - available):
            issues.append({"game_id": game_id, "reason": f"missing_{source_name}"})
        for game_id in sorted(available - scheduled):
            issues.append({"game_id": game_id, "reason": f"extra_{source_name}"})
    for game_id in sorted(scheduled & player_by_id.keys() & team_by_id.keys()):
        player_side = next((side for side in player_by_id[game_id]["teams"]
                            if side["team"] == team_name), None)
        team_side = next((side for side in team_by_id[game_id]["teams"]
                          if side["team"] == team_name), None)
        if player_side is None or team_side is None:
            issues.append({"game_id": game_id, "reason": "team_side_missing"})
            continue
        sums = defaultdict(Decimal)
        for category in player_side["categories"]:
            if category["name"] != "receiving":
                continue
            for stat_type in category["types"]:
                if stat_type["name"] in ("REC", "YDS"):
                    sums[stat_type["name"]] += sum(
                        (Decimal(athlete["stat"]) for athlete in stat_type["athletes"]), Decimal(0))
        team_stats = {stat["category"]: stat["stat"] for stat in team_side["stats"]}
        try:
            completions = Decimal(team_stats["completionAttempts"].split("-")[0])
            passing_yards = Decimal(team_stats["netPassingYards"])
        except (KeyError, InvalidOperation):
            issues.append({"game_id": game_id, "reason": "team_passing_stats_missing"})
            continue
        if sums["REC"] != completions or sums["YDS"] != passing_yards:
            issues.append({"game_id": game_id, "reason": "receiving_team_total_mismatch",
                           "player_receptions": str(sums["REC"]), "team_completions": str(completions),
                           "player_receiving_yards": str(sums["YDS"]),
                           "team_passing_yards": str(passing_yards)})
    return issues


def receiving_reconciliation(season_rows, games_by_team):
    season_values = defaultdict(Decimal)
    for row in season_rows:
        if row["team"] in games_by_team and row["statType"] in ("REC", "YDS"):
            season_values[(row["team"], str(row["playerId"]), row["statType"])] += Decimal(row["stat"])
    game_values = defaultdict(Decimal)
    for team_name, games in games_by_team.items():
        for game in games:
            for team in game["teams"]:
                if team["team"] != team_name:
                    continue
                for category in team["categories"]:
                    if category["name"] != "receiving":
                        continue
                    for stat_type in category["types"]:
                        if stat_type["name"] not in ("REC", "YDS"):
                            continue
                        for athlete in stat_type["athletes"]:
                            game_values[(team_name, str(athlete["id"]), stat_type["name"])] += Decimal(
                                athlete["stat"])
    discrepancies = []
    for team, player_id, stat_type in sorted(season_values.keys() | game_values.keys()):
        key = (team, player_id, stat_type)
        if season_values.get(key, Decimal(0)) != game_values.get(key, Decimal(0)):
            discrepancies.append({
                "team": team, "player_id": player_id, "stat_type": stat_type,
                "season_value": str(season_values[key]) if key in season_values else None,
                "game_total": str(game_values[key]) if key in game_values else None,
            })
    return discrepancies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/cfbd"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reuse-raw", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    key = os.environ.get("CFBD_API_KEY")
    if not key:
        parser.error("CFBD_API_KEY is missing")
    players = missing_receivers(args.raw_dir, args.year)
    games_by_team = {}
    team_stats_by_team = {}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        requests = {
            executor.submit(get_records, path, args.year, key, args.raw_dir,
                            {"team": team, "seasonType": "regular"}, args.reuse_raw): (team, path)
            for team in sorted({player["destination"] for player in players})
            for path in ("/games/players", "/games/teams")
        }
        for request in as_completed(requests):
            team, path = requests[request]
            if path == "/games/players":
                games_by_team[team] = request.result()
            else:
                team_stats_by_team[team] = request.result()
            print(f"Checked {team} {path}", flush=True)
    schedule = saved_records(args.raw_dir, "/games", args.year,
                             {"seasonType": "regular", "classification": "fbs"})
    team_issues = {team: verify_team_receiving(schedule, games_by_team[team],
                                                team_stats_by_team[team], team)
                   for team in games_by_team}
    results = [boxscore_evidence(player, games_by_team[player["destination"]]) for player in players]
    for result in results:
        result["boxscore_snapshot"] = str(
            args.raw_dir / f"games_players_{args.year}_team_{result['destination']}_seasonType_regular.json")
        if result["has_receiving_entry"]:
            result["receiving_label_status"] = "observed_game_receiving"
        elif not team_issues[result["destination"]]:
            result["receiving_label_status"] = "verified_zero_from_game_boxes"
        else:
            result["receiving_label_status"] = "unknown_incomplete_game_boxes"
    season_rows = saved_records(args.raw_dir, "/stats/player/season", args.year,
                                {"seasonType": "regular", "category": "receiving"})
    discrepancies = receiving_reconciliation(season_rows, games_by_team)
    summary = Counter(result["status"] for result in results)
    summary["destination_position_changed"] = sum(
        result["portal_position"] != result["destination_roster_position"] for result in results)
    summary["receiving_field_discrepancies"] = len(discrepancies)
    summary["receiving_players_with_discrepancies"] = len({
        (row["team"], row["player_id"]) for row in discrepancies})
    summary.update(Counter(result["receiving_label_status"] for result in results))
    output = args.output or Path(f"outputs/boxscore_presence_{args.year}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "year": args.year,
        "scope": "FBS-to-FBS, uniquely linked WR/TE portal entries without regular-season REC row",
        "interpretation": "A nonzero box-score stat confirms credited activity. Validated complete game receiving totals can establish zero receiving production; box-score absence never proves DNP.",
        "summary": dict(summary),
        "players": results,
        "team_game_validation_issues": team_issues,
        "receiving_reconciliation_discrepancies": discrepancies,
    }, indent=2) + "\n")
    print(f"Wrote {output}: {len(results)} players; {summary['confirmed_stat_activity']} with nonzero game stats")


if __name__ == "__main__":
    main()
