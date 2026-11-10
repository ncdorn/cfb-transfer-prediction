"""Build the retrospective Phase 1 dataset offline, with conservative identity exclusions."""

import argparse
import hashlib
import json
import math
import os
import platform
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from urllib.parse import urlencode

from audit_boxscore_presence import verify_team_receiving
from audit_same_school import audit_year, roster_ids
from finalize_phase0_audit import POSITIONS, game_validation, stat_index
from phase0_audit import BASE_URL, normalized_name, roster_index


TEAM_FIELDS = ("netPassingYards", "passAttempts", "rushingYards", "rushingAttempts")
CONTEXT_FIELDS = (*TEAM_FIELDS, "playVolume", "passFraction")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def number(value, count=False):
    if value is None:
        return None
    result = Decimal(str(value))
    if not result.is_finite() or (count and (result < 0 or result != result.to_integral_value())):
        raise ValueError(f"Invalid {'count' if count else 'numeric'} value: {value}")
    result = float(result)
    if not math.isfinite(result):
        raise ValueError(f"Numeric overflow: {value}")
    return result


class Snapshots:
    def __init__(self, root):
        self.root = root
        self.sources = {}

    def load(self, path, year, params=None):
        params = params or {}
        suffix = "".join(f"_{key}_{value}" for key, value in params.items())
        filename = path.strip("/").replace("/", "_") + f"_{year}{suffix}.json"
        file = self.root / filename
        payload = file.read_bytes()  # No network or empty-cache fallback.
        saved = json.loads(payload)
        expected = f"{BASE_URL}{path}?{urlencode({'year': year, **params})}"
        records = saved["records"]
        if saved["url"] != expected or not isinstance(records, list) or not records:
            raise ValueError(f"Invalid or empty core snapshot: {file}")
        if datetime.fromisoformat(saved["retrieved_at"].replace("Z", "+00:00")).tzinfo is None:
            raise ValueError(f"Snapshot retrieval time lacks a timezone: {file}")
        if path in ("/stats/player/season", "/stats/season", "/player/portal") and any(
                r["season"] != year for r in records):
            raise ValueError(f"Unexpected season in {file}")
        if path == "/stats/player/season" and any(r["category"] != params["category"] for r in records):
            raise ValueError(f"Unexpected category in {file}")
        self.sources[str(file)] = {"path": str(file), "url": saved["url"],
                                   "retrieved_at": saved["retrieved_at"], "sha256": hashlib.sha256(payload).hexdigest(),
                                   "record_count": len(records)}
        return records, str(file)


def history_for(player_id, name, position, year, rosters, stats, stat_names, source_paths):
    """Three calendar slots; an absent roster never establishes pre-career padding."""
    category, count_field = POSITIONS[position]
    history = []
    for season in range(year - 3, year):
        entries = rosters[season].get(player_id, [])
        reason = None
        if not entries:
            reason = "missing_roster"
        elif len(entries) != 1:
            reason = "ambiguous_roster_id"
        elif normalized_name(entries[0]["firstName"], entries[0]["lastName"]) != normalized_name(name):
            reason = "roster_name_disagreement"
        school = entries[0]["team"] if reason is None else None
        names = stat_names[season].get((player_id, school), set())
        if reason is None and any(normalized_name(n) != normalized_name(name) for n in names):
            reason = "stat_name_disagreement"
        values = stats[season].get((player_id, school, category), {}) if reason is None else {}
        pair = [number(values.get(count_field), count=True), number(values.get("YDS"))]
        history.append({"year": season, "season_offset": season - year, "school": school,
                        "values": pair, "observed_mask": [v is not None for v in pair],
                        "roster_present": bool(entries), "roster_verified": reason is None,
                        "padding": False, "unavailable_reason": reason,
                        "sources": [source_paths[(season, "roster")], source_paths[(season, category)]]})
    return history


def destination_context(fields):
    values = [number(fields.get(f), count=f in ("passAttempts", "rushingAttempts")) for f in TEAM_FIELDS]
    attempts, carries = values[1], values[3]
    volume = attempts + carries if attempts is not None and carries is not None else None
    fraction = attempts / volume if volume is not None and volume > 0 else None
    return values + [volume, fraction]


def feature_views(row):
    """Both views carry identical information, including calendar order and masks."""
    history = row["history"]
    common = {"example_id": row["example_id"], "cohort": row["cohort"],
              "player_id": row["player_id"], "outcome_year": row["outcome_year"],
              "position": row["position"], "targets": row["targets"],
              "target_mask": row["target_mask"], "destination": row["destination_values"],
              "destination_mask": [v is not None for v in row["destination_values"]],
              "season_offsets": [h["season_offset"] for h in history],
              "roster_present": [h["roster_present"] for h in history],
              "roster_verified": [h["roster_verified"] for h in history],
              "padding_mask": [h["padding"] for h in history]}
    values = [h["values"] for h in history]
    masks = [h["observed_mask"] for h in history]
    return ({**common, "history": [v for pair in values for v in pair],
             "history_mask": [m for pair in masks for m in pair]},
            {**common, "history": values, "history_mask": masks})


def summary(rows):
    return {"rows": len(rows), "athletes": len({r["player_id"] for r in rows}),
            "by_position": dict(sorted(Counter(r["position"] for r in rows).items())),
            "history_depth": {str(n): sum(sum(all(h["observed_mask"]) for h in r["history"]) == n
                                           for r in rows) for n in range(4)},
            "any_stat_history_depth": {str(n): sum(r["any_stat_history_depth"] == n for r in rows)
                                       for n in range(4)},
            "label_status": dict(sorted(Counter(r["label_status"] for r in rows).items()))}


def evaluation_scales(training, heldout):
    scales = {}
    for position in POSITIONS:
        values = [r["targets"][1] for r in training if r["position"] == position and r["target_mask"][1]]
        if len(values) < 2 or not any(r["position"] == position and r["target_mask"][1] for r in heldout):
            raise ValueError(f"Insufficient labels for {position}")
        mean = sum(values) / len(values)
        scale = math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError(f"Invalid evaluation scale for {position}")
        scales[position] = scale
    return scales


def make_folds(rows, heldout_years):
    folds = {}
    for year in heldout_years:
        training = [r for r in rows if r["cohort"] == "transfer" and r["outcome_year"] < year]
        heldout = [r for r in rows if r["cohort"] == "transfer" and r["outcome_year"] == year]
        pretraining = [r for r in rows if r["cohort"] == "same_school" and r["outcome_year"] < year]
        heldout_ids = {r["player_id"] for r in heldout}
        internal_year = year - 1
        partitions = {"transfer_train": training, "heldout": heldout, "pretraining": pretraining,
                      "internal_transfer_train": [r for r in training if r["outcome_year"] < internal_year],
                      "internal_transfer_validation": [r for r in training if r["outcome_year"] == internal_year],
                      "internal_pretraining": [r for r in pretraining if r["outcome_year"] < internal_year],
                      "pretraining_duration_train": [r for r in pretraining if r["outcome_year"] < internal_year],
                      "pretraining_duration_validation": [r for r in pretraining if r["outcome_year"] == internal_year],
                      "internal_pretraining_duration_train": [r for r in pretraining if r["outcome_year"] < internal_year - 1],
                      "internal_pretraining_duration_validation": [r for r in pretraining if r["outcome_year"] == internal_year - 1]}
        folds[str(year)] = {"role": "test" if year == 2025 else "validation",
                            "evaluation_yards_scales_ddof0": evaluation_scales(training, heldout),
                            "internal_evaluation_yards_scales_ddof0": evaluation_scales(
                                partitions["internal_transfer_train"], partitions["internal_transfer_validation"]),
                            "partitions": {k: [r["example_id"] for r in v] for k, v in partitions.items()},
                            "counts": {k: summary(v) for k, v in partitions.items()},
                            "overlap": {k: {"athletes": len(heldout_ids & {r["player_id"] for r in v}),
                                            "rows": sum(r["player_id"] in heldout_ids for r in v)}
                                        for k, v in (("transfer_train", training), ("pretraining", pretraining))},
                            "athlete_purged_partitions": {
                                k: [r["example_id"] for r in v if r["player_id"] not in heldout_ids]
                                for k, v in partitions.items() if k != "heldout"}}
    return folds


def compute_estimate(folds, config):
    budget = config["compute_budget"]
    batch = budget["batch_size"]
    steps = lambda n, epochs: math.ceil(n / batch) * epochs
    development = 0
    for year in (2023, 2024):
        counts = folds[str(year)]["counts"]
        # Four transfer models, with internal duration selection and outer refitting.
        development += 4 * sum(steps(counts[k]["rows"], budget["max_transfer_epochs"])
                               for k in ("internal_transfer_train", "transfer_train"))
        # Two pretrained encoders, each with separate internal/outer boundary checkpoints.
        development += 2 * sum(steps(counts[k]["rows"], budget["max_pretraining_epochs"])
                               for k in ("internal_pretraining_duration_train", "internal_pretraining",
                                         "pretraining_duration_train", "pretraining"))
    multiplier = len(config["seeds"]) * budget["max_configurations_per_architecture"]
    final = folds["2025"]["counts"]
    final_steps = len(config["seeds"]) * (
        4 * steps(final["transfer_train"]["rows"], budget["max_transfer_epochs"])
        + 2 * steps(final["pretraining"]["rows"], budget["max_pretraining_epochs"]))
    return {"required_matrix_development_fit_ceiling": 32 * multiplier,
            "required_matrix_final_fit_ceiling": 6 * len(config["seeds"]),
            "required_matrix_development_optimizer_step_ceiling": development * multiplier,
            "required_matrix_final_optimizer_step_ceiling": final_steps,
            "scope": "Required two-by-two matrix only; baselines and ablations share the device-hour cap.",
            "wall_time": "Unmeasured. Benchmark throughput in the pilot before launching the full schedule."}


def build(args):
    started = time.perf_counter()
    config = json.loads(args.config.read_text())
    if config["history_length"] != 3 or config["transfer_outcome_years"] != list(range(2021, 2026)):
        raise ValueError("This contract requires three-season histories and 2021–2025 transfers")
    if config["pretraining_outcome_years"] != list(range(2014, 2025)) or config["heldout_years"] != [2023, 2024, 2025]:
        raise ValueError("Unexpected pretraining years or temporal folds")
    if config["seeds"] != [0, 1, 2] or any(
            not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value <= 0
            for value in config["compute_budget"].values()):
        raise ValueError("Use fixed seeds 0/1/2 and positive finite compute limits")
    snapshots = Snapshots(args.raw_dir)
    rosters, roster_names, teams, stats, stat_names, paths, portals = {}, {}, {}, {}, {}, {}, {}
    stat_schools = {}
    roster_duplicates = {}
    for year in range(2011, 2026):
        records, paths[(year, "roster")] = snapshots.load("/roster", year)
        rosters[year], roster_duplicates[year] = roster_ids(records)
        roster_names[year] = roster_index(records)
        records, paths[(year, "fbs")] = snapshots.load("/teams/fbs", year)
        teams[year] = {r["school"] for r in records}
        records = []
        stat_names[year] = defaultdict(set)
        stat_schools[year] = defaultdict(set)
        for category in ("passing", "rushing", "receiving"):
            current, paths[(year, category)] = snapshots.load(
                "/stats/player/season", year, {"seasonType": "regular", "category": category})
            records.extend(current)
            for r in current:
                stat_names[year][(str(r["playerId"]), r["team"])].add(r["player"])
                stat_schools[year][str(r["playerId"])].add(r["team"])
        stats[year] = stat_index(records)
        if year >= 2021:
            portals[year], paths[(year, "portal")] = snapshots.load("/player/portal", year)
        print(f"Loaded {year} player sources", flush=True)
    context = defaultdict(dict)
    for year in range(2020, 2025):
        records, paths[(year, "team")] = snapshots.load("/stats/season", year, {"classification": "fbs"})
        for r in records:
            key = (year, r["team"])
            if r["statName"] in context[key]:
                raise ValueError(f"Duplicate team stat: {key} {r['statName']}")
            context[key][r["statName"]] = r["statValue"]
    rows, reviews = [], []
    box_cache = {}

    def outcome(player_id, school, year, position, verify_boxes):
        category, count_field = POSITIONS[position]
        fields = stats[year].get((player_id, school, category), {})
        pair = [number(fields.get(count_field), count=True), number(fields.get("YDS"))]
        source = [paths[(year, category)]]
        if all(v is not None for v in pair) or not verify_boxes:
            status = "observed_season" if all(v is not None for v in pair) else "unknown_season_pair"
            return pair, status, source
        key = (year, school, category)
        if key not in box_cache:
            player_games, player_path = snapshots.load("/games/players", year, {"team": school, "seasonType": "regular"})
            team_games, team_path = snapshots.load("/games/teams", year, {"team": school, "seasonType": "regular"})
            schedule, schedule_path = snapshots.load("/games", year, {"seasonType": "regular", "classification": "fbs"})
            for games in (schedule, player_games, team_games):
                if len({g["id"] for g in games}) != len(games):
                    raise ValueError(f"Duplicate game IDs for {school} {year}")
            completed = [g for g in schedule if g["completed"] and school in (g["homeTeam"], g["awayTeam"])]
            if not completed:
                raise ValueError(f"No completed regular-season games for {school} {year}")
            validator = verify_team_receiving if category == "receiving" else game_validation
            issues = (validator(schedule, player_games, team_games, school) if category == "receiving"
                      else validator(schedule, player_games, team_games, school, category))
            # Reduce the raw boxes once per school/category; do not retain all box responses in memory.
            totals = defaultdict(lambda: [Decimal(0), Decimal(0)])
            credited = set()
            names = defaultdict(set)
            for game in player_games:
                for side in game["teams"]:
                    if side["team"] != school:
                        continue
                    for cat in side["categories"]:
                        if cat["name"] != category:
                            continue
                        for stat in cat["types"]:
                            field = "C/ATT" if category == "passing" else count_field
                            if stat["name"] not in (field, "YDS"):
                                continue
                            index = 0 if stat["name"] == field else 1
                            for athlete in stat["athletes"]:
                                athlete_id = str(athlete["id"])
                                totals[athlete_id][index] += Decimal(athlete["stat"].split("/")[-1])
                                credited.add(athlete_id)
                                names[athlete_id].add(athlete["name"])
            box_cache[key] = (dict(totals), credited, dict(names), issues,
                              [player_path, team_path, schedule_path])
        totals, credited, names, issues, source = box_cache[key]
        if issues:
            return pair, "unknown_incomplete_game_reconciliation", source
        return ([number(v, count=i == 0) for i, v in enumerate(totals.get(player_id, [0, 0]))],
                "observed_game_box" if player_id in credited else "verified_zero_from_game_boxes", source)

    def add(cohort, player_id, name, school, year, position, reasons, evidence, verify_boxes=False):
        names = stat_names[year].get((player_id, school), set())
        if any(normalized_name(n) != normalized_name(name) for n in names):
            reasons.append("outcome_stat_name_disagreement")
        other_schools = sorted(stat_schools[year].get(player_id, set()) - {school})
        if other_schools:
            reasons.append("outcome_stats_at_other_school")
        targets, status, label_sources = outcome(player_id, school, year, position, verify_boxes and not reasons)
        if status == "observed_game_box":
            box_names = box_cache[(year, school, POSITIONS[position][0])][2].get(player_id, set())
            if any(normalized_name(n) != normalized_name(name) for n in box_names):
                reasons.append("outcome_box_name_disagreement")
        if not all(v is not None for v in targets) or status.startswith("unknown"):
            reasons.append("unknown_target_pair")
        review = {"cohort": cohort, "player_id": player_id, "player_name": name, "school": school,
                  "outcome_year": year, "position": position, "reasons": sorted(set(reasons)),
                  "outcome_stat_names": sorted(names), "other_stat_schools": other_schools,
                  "targets": targets, "target_mask": [v is not None for v in targets],
                  "label_status": status, "label_sources": label_sources, **evidence}
        reviews.append(review)
        if reasons:
            return
        history = history_for(player_id, name, position, year, rosters, stats, stat_names, paths)
        observed_any = 0
        for h in history:
            if h["roster_verified"] and any(stats[h["year"]].get((player_id, h["school"], c)) for c in ("passing", "rushing", "receiving")):
                observed_any += 1
        destination = (destination_context(context[(year - 1, school)]) if cohort == "transfer"
                       else [None] * len(CONTEXT_FIELDS))
        row = {"example_id": f"{cohort}:{year}:{player_id}:{school}", "cohort": cohort,
               "player_id": player_id, "player_name": name, "school": school, "outcome_year": year,
               "position": position, "cutoff": f"{year}-08-01T00:00:00Z",
               "history": history, "any_stat_history_depth": observed_any,
               "destination_year": year - 1, "destination_values": destination,
               "destination_sources": [paths[(year - 1, "team")]] if cohort == "transfer" else [],
               "targets": targets, "target_mask": [True, True], "label_status": status,
               "label_sources": label_sources, "cohort_sources": evidence["sources"]}
        rows.append(row)

    for year in range(2021, 2026):
        for entry in portals[year]:
            position, school = entry.get("position"), entry.get("destination")
            if position not in POSITIONS or school not in teams[year] or entry["origin"] not in teams[year - 1]:
                continue
            name = f"{entry['firstName']} {entry['lastName']}"
            prior = roster_names[year - 1].get((entry["origin"], normalized_name(name)), [])
            following = roster_names[year].get((school, normalized_name(name)), [])
            evidence = {"origin": entry["origin"], "transfer_date": entry.get("transferDate"),
                        "origin_matches": len(prior), "destination_matches": len(following),
                        "sources": [paths[(year, "portal")], paths[(year - 1, "roster")], paths[(year, "roster")],
                                    paths[(year - 1, "fbs")], paths[(year, "fbs")]]}
            reasons = []
            date = entry.get("transferDate")
            if not date or datetime.fromisoformat(date.replace("Z", "+00:00")) >= datetime(year, 8, 1, tzinfo=timezone.utc):
                reasons.append("missing_or_late_portal_date")
            if len(prior) != 1 or len(following) != 1 or str(prior[0]["id"]) != str(following[0]["id"]):
                reviews.append({"cohort": "transfer", "player_name": name, "outcome_year": year,
                                "position": position, "school": school,
                                "reasons": reasons + ["unresolved_roster_identity"], **evidence})
                continue
            player_id = str(prior[0]["id"])
            evidence.update(origin_position=prior[0]["position"], destination_position=following[0]["position"])
            if position != prior[0]["position"] or position != following[0]["position"]:
                reasons.append("portal_roster_position_disagreement")
            if len(rosters[year - 1][player_id]) != 1 or len(rosters[year][player_id]) != 1:
                reasons.append("ambiguous_roster_id")
            add("transfer", player_id, name, school, year, position, reasons, evidence, verify_boxes=True)
        print(f"Reviewed {year} transfers", flush=True)
    for year in config["pretraining_outcome_years"]:
        current, excluded = audit_year(year, rosters, teams, stats, portals)
        reviews.extend({"cohort": "same_school", "outcome_year": year, **r, "reasons": [r["reason"]]}
                       for r in excluded)
        for row in current:
            evidence = {"sources": [paths[(year - 1, "roster")], paths[(year, "roster")],
                                    paths[(year - 1, "fbs")], paths[(year, "fbs")]],
                        "prior_position": row["position"], "outcome_position": row["outcome_roster_position"]}
            add("same_school", row["player_id"], row["player_name"], row["school"], year,
                row["position"], ["roster_position_changed"] if row["position_changed"] else [], evidence)
        print(f"Reviewed {year} same-school transitions", flush=True)
    event_counts = Counter((r["cohort"], r["player_id"], r["outcome_year"]) for r in rows)
    if any(n > 1 for n in event_counts.values()):
        raise ValueError("Duplicate athlete/outcome-year events; adjudicate before freezing")
    rows.sort(key=lambda r: r["example_id"])
    folds = make_folds(rows, config["heldout_years"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for filename, view in (("source.jsonl", None), ("flat.jsonl", 0), ("sequence.jsonl", 1)):
        file = args.output_dir / filename
        with file.open("w") as stream:
            for row in rows:
                record = row if view is None else feature_views(row)[view]
                stream.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
        outputs[filename] = {"path": str(file), "sha256": digest(file), "bytes": file.stat().st_size}
    review_file = args.output_dir / "review.jsonl"
    with review_file.open("w") as stream:
        for row in reviews:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    outputs[review_file.name] = {"path": str(review_file), "sha256": digest(review_file), "bytes": review_file.stat().st_size}
    report = {"dataset_version": config["dataset_version"], "benchmark": "retrospective_preseason",
              "built_at": datetime.now(timezone.utc).isoformat(), "new_api_requests": 0,
              "config": config, "config_sha256": digest(args.config),
              "schema": {"history_value_fields": ["position_count", "position_yards"],
                         "history_order": [-3, -2, -1], "destination_fields": CONTEXT_FIELDS,
                         "position_order": list(POSITIONS),
                         "targets": {p: [count, "YDS"] for p, (_, count) in POSITIONS.items()},
                         "missing_values": "null with false observation masks; no implicit zero filling",
                         "padding": "All false: roster absence cannot establish a pre-career season"},
              "script_hashes": {str(p): digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
              "sources": sorted(snapshots.sources.values(), key=lambda s: s["path"]), "outputs": outputs,
              "summary": {c: summary([r for r in rows if r["cohort"] == c]) for c in ("transfer", "same_school")},
              "by_year_position": {c: {str(y): {p: summary([r for r in rows if r["cohort"] == c and r["outcome_year"] == y and r["position"] == p])
                                                for p in POSITIONS} for y in sorted({r["outcome_year"] for r in rows if r["cohort"] == c})}
                                   for c in ("transfer", "same_school")},
              "exclusion_reasons": {c: dict(sorted(Counter(reason for r in reviews if r["cohort"] == c for reason in r["reasons"]).items()))
                                    for c in ("transfer", "same_school")},
              "history_unavailable_reasons": dict(Counter(h["unavailable_reason"] for r in rows for h in r["history"] if h["unavailable_reason"])),
              "duplicate_roster_rows_collapsed": roster_duplicates,
              "game_validation_issues": {f"{y}|{s}|{c}": result[3] for (y, s, c), result in box_cache.items() if result[3]},
              "folds": folds, "compute_estimate": compute_estimate(folds, config),
              "build_seconds": time.perf_counter() - started,
              "hardware": {"machine": platform.machine(), "logical_cpus": os.cpu_count()},
              "limitations": ["Destination knowledge by August 1 is unverified.",
                              "Historical roster position timing and identity continuity lack independent certification.",
                              "Unresolved aliases are excluded, not resolved by fuzzy matching.",
                              "Unknown same-school labels are excluded; observed-label selection may underrepresent zeros.",
                              "Calendar gaps are missing observations, never inferred pre-career padding.",
                              "Compute limits are ceilings; training throughput has not been measured."]}
    manifest_file = args.output_dir / "manifest.json"
    manifest_file.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: report[k] for k in ("dataset_version", "summary", "exclusion_reasons", "build_seconds")}, indent=2))
    print(f"Wrote {manifest_file}; {len(snapshots.sources)} hashed snapshots, zero API calls")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/phase1.json"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/cfbd"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/phase1"))
    build(parser.parse_args())


if __name__ == "__main__":
    main()
