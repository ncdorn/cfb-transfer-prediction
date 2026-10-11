"""Build an auditable transfer table and check missing QB/RB outcomes against game boxes."""

import argparse
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal, InvalidOperation
from pathlib import Path

from audit_boxscore_presence import saved_records
from phase0_audit import get_records, normalized_name, roster_index


POSITIONS = {"QB": ("passing", "ATT"), "RB": ("rushing", "CAR"),
             "WR": ("receiving", "REC"), "TE": ("receiving", "REC")}
CUTOFF_MONTH_DAY = "08-01"


def stat_index(records):
    indexed = defaultdict(dict)
    for row in records:
        key = (str(row["playerId"]), row["team"], row["category"])
        field = row["statType"]
        if field in indexed[key]:
            raise ValueError(f"Duplicate player stat {key} {field}")
        indexed[key][field] = row["stat"]
    return indexed


def game_validation(schedule, player_games, team_games, team_name, category):
    """Require complete games and player totals matching team totals for one stat category."""
    scheduled = {game["id"] for game in schedule
                 if game["completed"] and team_name in (game["homeTeam"], game["awayTeam"])}
    player_by_id = {game["id"]: game for game in player_games}
    team_by_id = {game["id"]: game for game in team_games}
    issues = []
    for source, available in (("player", set(player_by_id)), ("team", set(team_by_id))):
        for game_id in sorted(scheduled - available):
            issues.append({"game_id": game_id, "reason": f"missing_{source}_box"})
        for game_id in sorted(available - scheduled):
            issues.append({"game_id": game_id, "reason": f"extra_{source}_box"})
    for game_id in sorted(scheduled & player_by_id.keys() & team_by_id.keys()):
        player_side = next((side for side in player_by_id[game_id]["teams"]
                            if side["team"] == team_name), None)
        team_side = next((side for side in team_by_id[game_id]["teams"]
                          if side["team"] == team_name), None)
        if player_side is None or team_side is None:
            issues.append({"game_id": game_id, "reason": "team_side_missing"})
            continue
        categories = [item for item in player_side["categories"] if item["name"] == category]
        if len(categories) != 1:
            issues.append({"game_id": game_id, "reason": "player_category_missing_or_duplicate"})
            continue
        stat_names = ("C/ATT", "YDS") if category == "passing" else ("CAR", "YDS")
        totals = {}
        try:
            for name in stat_names:
                stat_type = next(item for item in categories[0]["types"] if item["name"] == name)
                totals[name] = sum((Decimal(athlete["stat"].split("/")[-1])
                                    for athlete in stat_type["athletes"]), Decimal(0))
            team_stats = {item["category"]: item["stat"] for item in team_side["stats"]}
            if category == "passing":
                expected = {"C/ATT": Decimal(team_stats["completionAttempts"].split("-")[-1]),
                            "YDS": Decimal(team_stats["netPassingYards"])}
            else:
                expected = {"CAR": Decimal(team_stats["rushingAttempts"]),
                            "YDS": Decimal(team_stats["rushingYards"])}
        except (KeyError, StopIteration, InvalidOperation):
            issues.append({"game_id": game_id, "reason": "required_stat_missing_or_invalid"})
            continue
        if totals != expected:
            issues.append({"game_id": game_id, "reason": "player_team_total_mismatch",
                           "player_totals": {name: str(value) for name, value in totals.items()},
                           "team_totals": {name: str(value) for name, value in expected.items()}})
    return issues


def player_game_values(games, team_name, player_id, category):
    expected = ("C/ATT", "YDS") if category == "passing" else ("CAR", "YDS")
    totals = {name: Decimal(0) for name in expected}
    games_listed = set()
    for game in games:
        side = next((side for side in game["teams"] if side["team"] == team_name), None)
        if side is None:
            continue
        for item in side["categories"]:
            if item["name"] != category:
                continue
            for stat_type in item["types"]:
                if stat_type["name"] not in totals:
                    continue
                for athlete in stat_type["athletes"]:
                    if str(athlete["id"]) == player_id:
                        games_listed.add(game["id"])
                        totals[stat_type["name"]] += Decimal(athlete["stat"].split("/")[-1])
    return totals, len(games_listed)


def load_key():
    key = os.environ.get("CFBD_API_KEY")
    if not key:
        raise ValueError("CFBD_API_KEY is missing; export it before running")
    return key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/cfbd"))
    parser.add_argument("--output", type=Path, default=Path("outputs/phase0_final_check.json"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    key = load_key()
    prior_stats = {}
    team_stats = {}
    for year in range(2020, 2026):
        rows = []
        for category in ("passing", "rushing", "receiving"):
            rows.extend(get_records("/stats/player/season", year, key, args.raw_dir,
                                    {"seasonType": "regular", "category": category}, True))
        prior_stats[year] = stat_index(rows)
        if year < 2025:
            team_stats[year] = get_records("/stats/season", year, key, args.raw_dir,
                                           {"classification": "fbs"}, True)
    team_stat_index = defaultdict(dict)
    for year, records in team_stats.items():
        for record in records:
            team_stat_index[(year, record["team"])][record["statName"]] = record["statValue"]

    rows = []
    schedules = {}
    receiver_evidence = {}
    for year in range(2021, 2026):
        origin = roster_index(saved_records(args.raw_dir, "/roster", year - 1))
        destination = roster_index(saved_records(args.raw_dir, "/roster", year))
        origin_teams = {item["school"] for item in saved_records(args.raw_dir, "/teams/fbs", year - 1)}
        destination_teams = {item["school"] for item in saved_records(args.raw_dir, "/teams/fbs", year)}
        receiver_evidence[year] = {
            (item["player_id"], item["destination"]): item
            for item in json.loads(Path(f"outputs/boxscore_presence_{year}.json").read_text())["players"]}
        schedules[year] = saved_records(args.raw_dir, "/games", year,
                                        {"seasonType": "regular", "classification": "fbs"})
        for entry in saved_records(args.raw_dir, "/player/portal", year):
            position = entry.get("position")
            school = entry.get("destination")
            if position not in POSITIONS or not school or entry["origin"] not in origin_teams or school not in destination_teams:
                continue
            name = normalized_name(entry["firstName"], entry["lastName"])
            origins = origin[(entry["origin"], name)]
            destinations = destination[(school, name)]
            transfer_date = entry.get("transferDate")
            row = {"outcome_year": year, "origin_year": year - 1,
                   "portal_position": position, "player_name": f"{entry['firstName']} {entry['lastName']}",
                   "origin": entry["origin"], "destination": school,
                   "transfer_date": transfer_date, "cutoff": f"{year}-{CUTOFF_MONTH_DAY}T00:00:00Z",
                   "portal_entry_before_cutoff": bool(transfer_date and transfer_date < f"{year}-{CUTOFF_MONTH_DAY}"),
                   "destination_known_by_cutoff": "unverified",
                   "origin_match_count": len(origins), "destination_match_count": len(destinations)}
            if len(origins) != 1 or len(destinations) != 1:
                row["link_status"] = "ambiguous_or_missing_roster_match"
            elif str(origins[0]["id"]) != str(destinations[0]["id"]):
                row["link_status"] = "roster_id_disagreement"
            else:
                player_id = str(origins[0]["id"])
                row.update(player_id=player_id, link_status="same_roster_id",
                           origin_roster_position=origins[0].get("position"),
                           destination_roster_position=destinations[0].get("position"))
                category, opportunity = POSITIONS[position]
                prior = prior_stats[year - 1][(player_id, entry["origin"], category)]
                outcome = prior_stats[year][(player_id, school, category)]
                production = "YDS"
                row["prior_season_opportunity"] = prior.get(opportunity)
                row["prior_season_yards"] = prior.get(production)
                row["prior_season_both_fields_present"] = opportunity in prior and production in prior
                context = team_stat_index[(year - 1, school)]
                row["destination_prior_team_stats"] = {
                    field: context.get(field) for field in ("netPassingYards", "passAttempts",
                                                             "rushingYards", "rushingAttempts")}
                row["destination_prior_team_context_complete"] = all(
                    value is not None for value in row["destination_prior_team_stats"].values())
                row["target_category"] = category
                row["target_opportunity_name"] = opportunity
                row["target_yards_name"] = production
                row["target_opportunity"] = outcome.get(opportunity)
                row["target_yards"] = outcome.get(production)
                row["label_status"] = ("observed_season" if opportunity in outcome and production in outcome
                                       else "unknown_missing_season_field")
                if position in ("WR", "TE") and row["label_status"].startswith("unknown"):
                    evidence = receiver_evidence[year].get((player_id, school))
                    if evidence:
                        row["target_game_box_snapshot"] = evidence["boxscore_snapshot"]
                    if evidence and evidence["receiving_label_status"] == "verified_zero_from_game_boxes":
                        row.update(target_opportunity="0", target_yards="0",
                                   label_status="verified_zero_from_game_boxes")
            rows.append(row)

    # A player can transfer in more than one year; duplicate events within a year are separate anomalies.
    event_counts = Counter((row["outcome_year"], row.get("player_id"), row["destination"])
                           for row in rows if row.get("player_id"))
    for row in rows:
        if row.get("player_id"):
            row["duplicate_linked_event_same_year_destination"] = event_counts[
                (row["outcome_year"], row["player_id"], row["destination"])] > 1
    missing_ball = [row for row in rows if row.get("player_id") and row["portal_position"] in ("QB", "RB")
                    and row["label_status"].startswith("unknown")]
    needed = {(row["outcome_year"], row["destination"]) for row in missing_ball}
    game_data = {}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        requests = {
            executor.submit(get_records, path, year, key, args.raw_dir,
                            {"team": school, "seasonType": "regular"}, True): (year, school, path)
            for year, school in needed for path in ("/games/players", "/games/teams")}
        for request in as_completed(requests):
            year, school, path = requests[request]
            game_data[(year, school, path)] = request.result()
            print(f"Checked {year} {school} {path}", flush=True)
    validation = {}
    for year, school in needed:
        players = game_data[(year, school, "/games/players")]
        teams = game_data[(year, school, "/games/teams")]
        for category in ("passing", "rushing"):
            validation[(year, school, category)] = game_validation(schedules[year], players, teams,
                                                                    school, category)
    for row in missing_ball:
        category, opportunity = POSITIONS[row["portal_position"]]
        year, school, player_id = row["outcome_year"], row["destination"], row["player_id"]
        player_games = game_data[(year, school, "/games/players")]
        values, listed_games = player_game_values(player_games, school, player_id, category)
        row["target_game_box_snapshot"] = str(args.raw_dir / f"games_players_{year}_team_{school}_seasonType_regular.json")
        row["target_game_stat_games"] = listed_games
        row["target_game_values"] = {field: str(value) for field, value in values.items()}
        issues = validation[(year, school, category)]
        row["team_game_validation_issue_count"] = len(issues)
        if not issues:
            row.update(target_opportunity=str(values["C/ATT" if category == "passing" else "CAR"]),
                       target_yards=str(values["YDS"]),
                       label_status="observed_game_box" if listed_games else "verified_zero_from_game_boxes")

    # The same athlete may appear in several outcome seasons. Keep seasons together for leakage review.
    player_years = defaultdict(set)
    for row in rows:
        row["label_mask"] = bool(row.get("player_id") and not row["label_status"].startswith("unknown"))
        if row.get("player_id"):
            player_years[row["player_id"]].add(row["outcome_year"])
    for row in rows:
        if row.get("player_id"):
            row["repeated_transfer_player_across_years"] = len(player_years[row["player_id"]]) > 1
            row["split"] = "train" if row["outcome_year"] <= 2023 else (
                "validation" if row["outcome_year"] == 2024 else "test")

    by_year_position = defaultdict(Counter)
    for row in rows:
        count = by_year_position[(row["outcome_year"], row["portal_position"])]
        count["candidates"] += 1
        count[row["link_status"]] += 1
        if row.get("player_id"):
            count[row["label_status"]] += 1
            count["prior_season_both_fields_present"] += row["prior_season_both_fields_present"]
            count["prior_team_context_complete"] += row["destination_prior_team_context_complete"]
            count["position_changed"] += row["portal_position"] != row["destination_roster_position"]
            count["duplicate_event"] += row["duplicate_linked_event_same_year_destination"]
            count["repeated_player"] += row["repeated_transfer_player_across_years"]
        count["portal_entry_on_or_after_cutoff"] += not row["portal_entry_before_cutoff"]
    output = {"scope": "FBS-to-FBS portal QB/RB/WR/TE, portal year mapped to outcome year",
              "cutoff": "August 1, 00:00 UTC of outcome year; destination date unverified",
              "summary": {f"{year}_{position}": dict(counts)
                          for (year, position), counts in sorted(by_year_position.items())},
              "game_validation_issues": {
                  f"{year}|{school}|{category}": issues for (year, school, category), issues in validation.items()
                  if issues},
              "rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(f"Wrote {args.output}: {len(rows)} candidates, {sum(bool(row.get('player_id')) for row in rows)} linked")


if __name__ == "__main__":
    main()
