"""Audit same-school regular-season labels without converting missing targets to zero."""

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from finalize_phase0_audit import POSITIONS, stat_index
from phase0_audit import get_records, normalized_name


def roster_ids(records):
    indexed = defaultdict(dict)
    duplicates = 0
    for player in records:
        if player["id"] is None:
            raise ValueError("Roster athlete ID is missing")
        key = (player["team"], normalized_name(player["firstName"], player["lastName"]),
               player["position"])
        athlete = indexed[str(player["id"])]
        duplicates += key in athlete
        athlete[key] = player
    return {key: list(value.values()) for key, value in indexed.items()}, duplicates


def audit_year(year, rosters, teams, stats, portals):
    """Use prior-roster position; outcome rosters establish membership only."""
    prior, outcome = rosters[year - 1], rosters[year]
    stat_schools = defaultdict(set)
    for athlete_id, school, _ in stats[year]:
        stat_schools[athlete_id].add(school)
    conflicts = defaultdict(list)
    for entry in portals.get(year, []):
        name = normalized_name(entry["firstName"], entry["lastName"])
        for school in {entry["origin"], entry.get("destination")} - {None}:
            conflicts[(school, name)].append(entry)
    rows = []
    exclusions = []
    for athlete_id, prior_entries in sorted(prior.items()):
        candidates = [p for p in prior_entries
                      if p["position"] in POSITIONS and p["team"] in teams[year - 1]]
        if not candidates:
            continue
        p = candidates[0]
        school = p["team"]
        name = normalized_name(p["firstName"], p["lastName"])
        reason = None
        following = outcome.get(athlete_id, [])
        if len(prior_entries) != 1:
            reason = "ambiguous_prior_roster_id"
        elif school not in teams[year]:
            reason = "school_not_fbs_in_outcome"
        elif not following:
            reason = "absent_outcome_roster_unknown_departure"
        elif len(following) != 1:
            reason = "ambiguous_outcome_roster_id"
        elif following[0]["team"] != school:
            reason = "different_outcome_school"
        elif normalized_name(following[0]["firstName"], following[0]["lastName"]) != name:
            reason = "roster_name_disagreement"
        elif conflicts[(school, name)]:
            reason = "conflicting_outcome_portal_record"
        elif stat_schools[athlete_id] - {school}:
            reason = "outcome_stats_at_other_school"
        if reason:
            exclusions.append({"player_id": athlete_id, "school": school,
                               "position": p["position"], "reason": reason})
            continue
        category, count_field = POSITIONS[p["position"]]
        targets = stats[year].get((athlete_id, school, category), {})
        count, yards = targets.get(count_field), targets.get("YDS")
        for value in (count, yards):
            if value is not None and not Decimal(value).is_finite():
                raise ValueError(f"Nonfinite target for {athlete_id} {year}")
        if count is not None and Decimal(count) < 0:
            raise ValueError(f"Negative production count for {athlete_id} {year}")
        history = []
        for history_year in range(year - 3, year):
            entries = rosters[history_year].get(athlete_id, [])
            valid = (len(entries) == 1 and
                     normalized_name(entries[0]["firstName"], entries[0]["lastName"]) == name)
            history_school = entries[0]["team"] if valid else None
            observed = valid and any(stats[history_year].get((athlete_id, history_school, c))
                                     for c in ("passing", "rushing", "receiving"))
            history.append({"year": history_year, "school": history_school,
                            "roster_verified": valid, "stat_season_observed": bool(observed)})
        rows.append({"player_id": athlete_id, "player_name": f"{p['firstName']} {p['lastName']}",
                     "school": school, "outcome_year": year, "position": p["position"],
                     "outcome_roster_position": following[0]["position"],
                     "position_changed": following[0]["position"] != p["position"],
                     "cutoff": f"{year}-08-01T00:00:00Z", "target_category": category,
                     "target_count_name": count_field, "target_count": count,
                     "target_yards": yards, "count_mask": count is not None,
                     "yards_mask": yards is not None,
                     "both_targets_observed": count is not None and yards is not None,
                     "any_target_observed": count is not None or yards is not None,
                     "history": history,
                     "observed_history_seasons": sum(h["stat_season_observed"] for h in history)})
    return rows, exclusions


def breakdown(rows):
    return {"continuers": len(rows),
            "unique_athletes": len({r["player_id"] for r in rows}),
            "unique_labeled_athletes": len({r["player_id"] for r in rows if r["any_target_observed"]}),
            "count_observed": sum(r["count_mask"] for r in rows),
            "yards_observed": sum(r["yards_mask"] for r in rows),
            "both_targets_observed": sum(r["both_targets_observed"] for r in rows),
            "any_target_observed": sum(r["any_target_observed"] for r in rows),
            "both_targets_unknown": sum(not r["any_target_observed"] for r in rows),
            "explicit_zero_count": sum(r["count_mask"] and Decimal(r["target_count"]) == 0 for r in rows),
            "position_changed": sum(r["position_changed"] for r in rows),
            "labeled_stat_name_disagreement": sum(
                r["any_target_observed"] and r.get("stat_name_disagreement", False) for r in rows),
            "history_depth_labeled": dict(sorted(Counter(
                str(r["observed_history_seasons"]) for r in rows if r["any_target_observed"]).items()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-year", type=int, default=2014)
    parser.add_argument("--end-year", type=int, default=2024)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/cfbd"))
    parser.add_argument("--output", type=Path, default=Path("outputs/same_school_audit.json"))
    parser.add_argument("--fetch-missing", action="store_true")
    args = parser.parse_args()
    if not 2014 <= args.start_year <= args.end_year <= 2024:
        parser.error("Use completed pretraining outcome seasons 2014–2024")
    key = os.environ.get("CFBD_API_KEY")
    sources = []
    requests = 0

    def load(path, year, params=None):
        nonlocal requests
        suffix = "_".join(f"{k}_{v}" for k, v in (params or {}).items())
        filename = path.strip("/").replace("/", "_") + f"_{year}" + (f"_{suffix}" if suffix else "") + ".json"
        file = args.raw_dir / filename
        if not file.exists():
            if not args.fetch_missing or not key:
                raise ValueError(f"Missing snapshot {file}; use --fetch-missing with CFBD_API_KEY")
            requests += 1
        records = get_records(path, year, key, args.raw_dir, params, reuse_raw=True)
        if not records:
            raise ValueError(f"Empty core snapshot: {file}")
        if path == "/stats/player/season" and any(
                r["season"] != year or r["category"] != params["category"] for r in records):
            raise ValueError(f"Unexpected season/category in {file}")
        if path == "/player/portal" and any(r["season"] != year for r in records):
            raise ValueError(f"Unexpected portal season in {file}")
        saved = json.loads(file.read_text())
        sources.append({"path": str(file), "url": saved["url"], "retrieved_at": saved["retrieved_at"],
                        "sha256": hashlib.sha256(file.read_bytes()).hexdigest(), "record_count": len(records)})
        return records

    rosters, teams, stats, portals, duplicates, stat_names = {}, {}, {}, {}, {}, {}
    for year in range(args.start_year - 3, args.end_year + 1):
        rosters[year], duplicates[year] = roster_ids(load("/roster", year))
        teams[year] = {r["school"] for r in load("/teams/fbs", year)}
        stat_rows = []
        for category in ("passing", "rushing", "receiving"):
            stat_rows.extend(load("/stats/player/season", year,
                                  {"seasonType": "regular", "category": category}))
        stats[year] = stat_index(stat_rows)
        stat_names[year] = defaultdict(set)
        for row in stat_rows:
            stat_names[year][(str(row["playerId"]), row["team"])].add(row["player"])
        if year >= 2021:
            portals[year] = load("/player/portal", year)
        print(f"Loaded {year}: {len(rosters[year])} athlete IDs, {len(stat_rows)} stat rows", flush=True)
    rows, exclusions = [], {}
    for year in range(args.start_year, args.end_year + 1):
        current, excluded = audit_year(year, rosters, teams, stats, portals)
        for row in current:
            names = sorted(stat_names[year][(row["player_id"], row["school"])])
            row["outcome_stat_names"] = names
            row["stat_name_disagreement"] = any(
                normalized_name(name) != normalized_name(row["player_name"]) for name in names)
        rows.extend(current)
        exclusions[str(year)] = excluded
    keys = {(r["player_id"], r["school"], r["outcome_year"]) for r in rows}
    if len(keys) != len(rows):
        raise ValueError("Duplicate same-school transitions")
    folds = {}
    transfer_file = Path("outputs/phase0_final_check.json")
    transfer_rows = json.loads(transfer_file.read_text())["rows"]
    for heldout in (2023, 2024, 2025):
        permitted = [r for r in rows if r["outcome_year"] < heldout]
        heldout_ids = {r["player_id"] for r in transfer_rows if r["outcome_year"] == heldout
                       and r.get("label_mask") and r["portal_entry_before_cutoff"]}
        labeled = [r for r in permitted if r["any_target_observed"]]
        overlap = heldout_ids & {r["player_id"] for r in labeled}
        folds[str(heldout)] = {**breakdown(permitted), "outcome_end": min(args.end_year, heldout - 1),
                               "heldout_labeled_transfer_athletes": len(heldout_ids),
                               "overlap_athletes": len(overlap),
                               "overlap_pretraining_rows": sum(r["player_id"] in overlap for r in labeled)}
    result = {"audited_at": datetime.now(timezone.utc).isoformat(),
              "scope": {"outcome_start": args.start_year, "outcome_end": args.end_year,
                        "history_start": args.start_year - 3, "season_type": "regular",
                        "positions": list(POSITIONS), "new_requests": requests},
              "summary": breakdown(rows),
              "by_year": {str(y): breakdown([r for r in rows if r["outcome_year"] == y])
                          for y in range(args.start_year, args.end_year + 1)},
              "by_position": {p: breakdown([r for r in rows if r["position"] == p]) for p in POSITIONS},
              "by_school": {school: breakdown([r for r in rows if r["school"] == school])
                            for school in sorted({r["school"] for r in rows})},
              "by_year_position": {str(y): {p: breakdown([r for r in rows if r["outcome_year"] == y
                                                          and r["position"] == p]) for p in POSITIONS}
                                   for y in range(args.start_year, args.end_year + 1)},
              "folds": folds, "duplicate_roster_rows_collapsed": duplicates,
              "source_coverage": {str(y): {
                  "fbs_schools": len(teams[y]),
                  "missing_fbs_roster_schools": sorted(teams[y] - {
                      p["team"] for entries in rosters[y].values() for p in entries}),
                  "missing_fbs_stat_schools": sorted(teams[y] - {school for _, school, _ in stats[y]})}
                  for y in rosters},
              "audit_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "transfer_overlap_source": {"path": str(transfer_file),
                  "sha256": hashlib.sha256(transfer_file.read_bytes()).hexdigest()},
              "exclusion_counts": dict(Counter(r["reason"] for items in exclusions.values() for r in items)),
              "exclusions": exclusions, "sources": sources, "rows": rows,
              "limitations": ["Missing targets remain unknown; no box-score zero reconciliation in this audit.",
                               "Roster continuity is retrospective label evidence, not dated return intent.",
                               "Portal conflicts checked for outcome years 2021 onward only.",
                               "Historical snapshot linkage is not external verification of identity.",
                               "Stat/roster display-name disagreements remain flagged for alias/identity review.",
                               "Roster positions show no adjacent-season changes; historical position availability is unverified.",
                               "History depth counts any observed passing/rushing/receiving stat season, not complete features."]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"summary": result["summary"], "folds": folds}, indent=2))


if __name__ == "__main__":
    main()
