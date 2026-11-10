"""Inventory R1 participation evidence offline; never certify GP from a cache hit."""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from urllib.parse import urlencode

from phase0_audit import BASE_URL, normalized_name


POSITIONS = ("QB", "RB", "WR", "TE")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_jsonl(path, rows):
    with path.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")


def read_frozen(dataset_dir):
    manifest_path = dataset_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["dataset_version"] != "retrospective-v1":
        raise ValueError("R1 inventory requires the archived retrospective-v1 dataset")
    tables = {}
    for name in ("source.jsonl", "review.jsonl"):
        path = dataset_dir / name
        if digest(path) != manifest["outputs"][name]["sha256"]:
            raise ValueError(f"Frozen table hash mismatch: {path}")
        with path.open() as stream:
            # Exclude the final test before constructing requests, including its histories.
            tables[name] = [row for line in stream if (row := json.loads(line))["outcome_year"] < 2025]
    return manifest, tables


def inventory_rows(rows):
    requests, unresolved, ids = {}, [], set()
    names = {}
    for row in rows:
        year, cohort = row["outcome_year"], row["cohort"]
        allowed = range(2021, 2025) if cohort == "transfer" else range(2014, 2025)
        if cohort not in ("transfer", "same_school") or year not in allowed:
            raise ValueError("Unexpected development cohort/year")
        if row["example_id"] in ids:
            raise ValueError("Duplicate source example")
        ids.add(row["example_id"])
        if row["position"] not in POSITIONS or row["cutoff"] != f"{year}-08-01T00:00:00Z":
            raise ValueError("Unexpected position or prediction cutoff")
        if [h["year"] for h in row["history"]] != list(range(year - 3, year)):
            raise ValueError("History must contain three ordered pre-cutoff calendar seasons")
        slots = [("outcome", year, row["school"], row["targets"], row["target_mask"],
                  row["label_sources"], row["label_status"], True)]
        slots += [("history", h["year"], h["school"], h["values"], h["observed_mask"],
                   h["sources"], h["unavailable_reason"], h["roster_verified"]) for h in row["history"]]
        for role, season, school, values, masks, sources, status, verified in slots:
            if not 2011 <= season <= 2024:
                raise ValueError("Participation request outside the development source boundary")
            if len(values) != 2 or len(masks) != 2 or any(type(m) is not bool for m in masks):
                raise ValueError("Expected count/yard values and boolean observation masks")
            if masks != [v is not None for v in values] or any(
                    v is not None and (isinstance(v, bool) or not math.isfinite(v)) for v in values):
                raise ValueError("Invalid production values or observation masks")
            if values[0] is not None and (values[0] < 0 or values[0] != int(values[0])):
                raise ValueError("Invalid production count")
            use = {"example_id": row["example_id"], "cohort": cohort, "outcome_year": year,
                   "cutoff": row["cutoff"], "role": role, "season": season, "position": row["position"],
                   "values": values, "observed_mask": masks, "production_sources": sources,
                   "identity_sources": row["cohort_sources"] if role == "outcome" else sources[:1],
                   "production_status": status,
                   "zero_production_verified": [v == 0 and status == "verified_zero_from_game_boxes" for v in values]}
            if school is None or not verified:
                if any(masks):
                    raise ValueError("Unresolved historical school has observed production")
                unresolved.append({"player_id": row["player_id"], "player_name": row["player_name"],
                                   "school": school, "reason": status or "unverified_school_identity", **use})
                continue
            key = (season, school, row["player_id"])
            identity = normalized_name(row["player_name"])
            if key in names and names[key] != identity:
                raise ValueError(f"Player/school/season identity collision: {key}")
            names[key] = identity
            record = requests.setdefault(key, {"player_id": row["player_id"], "school": school,
                                              "season": season, "original_names": [], "uses": []})
            if row["player_name"] not in record["original_names"]:
                record["original_names"].append(row["player_name"])
            record["uses"].append(use)
    for record in requests.values():
        record.update(games_played=None, games_observed=False, verification_tier="unknown",
                      accepted_game_ids=None, excluded_postseason_game_ids=None,
                      reported_gp_claims=[], candidate_identity_sources=[],
                      acceptance_reason="participation_evidence_not_audited")
    return [requests[key] for key in sorted(requests)], unresolved


def source_metadata(path, sources, expected=None):
    if str(path) in sources:
        entry = sources[str(path)]
        if expected is not None and entry["sha256"] != expected:
            raise ValueError(f"Source hash mismatch: {path}")
        return entry
    sha256 = digest(path)
    if expected is not None and sha256 != expected:
        raise ValueError(f"Source hash mismatch: {path}")
    saved = json.loads(path.read_text())
    if not saved["url"].startswith(("https://", "http://")):
        raise ValueError(f"Invalid source URL: {path}")
    if datetime.fromisoformat(saved["retrieved_at"].replace("Z", "+00:00")).tzinfo is None:
        raise ValueError(f"Source retrieval time lacks timezone: {path}")
    sources[str(path)] = {"path": str(path), "sha256": sha256, "url": saved["url"],
                          "retrieved_at": saved["retrieved_at"]}
    return sources[str(path)]


def schedule_candidates(seasons, raw_dir, sources):
    schedules, requests = {}, []
    for year in sorted(seasons):
        schedules[year] = {}
        ids = set()
        for horizon in ("regular", "postseason"):
            path = raw_dir / f"games_{year}_seasonType_{horizon}_classification_fbs.json"
            url = f"{BASE_URL}/games?{urlencode({'year': year, 'seasonType': horizon, 'classification': 'fbs'})}"
            request = {"season": year, "horizon": horizon, "url": url, "path": str(path), "cached": path.exists()}
            requests.append(request)
            if not path.exists():
                continue
            meta = source_metadata(path, sources)
            if meta["url"] != url:
                raise ValueError(f"Schedule URL mismatch: {path}")
            games = json.loads(path.read_text())["records"]
            if not isinstance(games, list) or (horizon == "regular" and not games):
                raise ValueError(f"Invalid schedule records: {path}")
            for game in games:
                if type(game["id"]) is not int or game["id"] <= 0:
                    raise ValueError(f"Invalid game ID: {path}")
                if game["id"] in ids:
                    raise ValueError(f"Duplicate game ID: {path}")
                ids.add(game["id"])
                if game["season"] != year or game["seasonType"] != horizon or type(game["completed"]) is not bool:
                    raise ValueError(f"Schedule scope mismatch: {path}")
            schedules[year][horizon] = games
    return schedules, requests


def build(dataset_dir, cfbd_dir, exposure_dirs, review_path, output_dir):
    if output_dir.exists():
        raise FileExistsError(f"Use a new R1 inventory directory: {output_dir}")
    manifest, tables = read_frozen(dataset_dir)
    records, unresolved = inventory_rows(tables["source.jsonl"])
    frozen_sources = {s["path"]: s for s in manifest["sources"]}
    sources = {}
    for row in records:
        for use in row["uses"]:
            for path in set(use["production_sources"] + use["identity_sources"]):
                source_metadata(Path(path), sources, frozen_sources[path]["sha256"])
    schedules, schedule_requests = schedule_candidates({r["season"] for r in records}, cfbd_dir, sources)
    groups = defaultdict(list)
    player_schools = defaultdict(set)
    for record in records:
        groups[(record["season"], record["school"])].append(record)
        player_schools[(record["season"], record["player_id"])].add(record["school"])
        filenames = [f"{prefix}{record['season']}_{record['player_id']}.json" for prefix in ("", "stats_")]
        for path in (root / name for root in exposure_dirs for name in filenames):
            if not path.exists():
                continue
            meta = source_metadata(path, sources)
            expected = ("https://sports.core.api.espn.com/v2/sports/football/leagues/college-football/seasons/"
                        f"{record['season']}/types/3/athletes/{record['player_id']}/statistics/0")
            if meta["url"] != expected:
                raise ValueError(f"Full-season candidate URL mismatch: {path}")
            saved = json.loads(path.read_text())
            if saved["http_status"] not in (200, 204, 404):
                raise ValueError(f"Unsuccessful cached candidate: {path}")
            claims = [s["value"] for c in (saved["record"]["splits"]["categories"] if saved["http_status"] == 200 else [])
                      if c["name"] == "general" for s in c["stats"] if s["name"] == "gamesPlayed"]
            if len(claims) > 1:
                raise ValueError(f"Duplicate reported GP claim: {path}")
            if claims and (isinstance(claims[0], bool) or not isinstance(claims[0], (float, int))
                           or not math.isfinite(claims[0]) or claims[0] < 0 or claims[0] != int(claims[0])):
                raise ValueError(f"Invalid reported GP claim: {path}")
            record["reported_gp_claims"].append({"source_path": str(path), "reported_games": claims[0] if claims else None,
                                                "reported_horizon": "full_season_including_postseason",
                                                "school_identity_verified": False, "accepted": False,
                                                "reason": "secondary_provider_identity_and_regular_horizon_unverified"})
        for root in exposure_dirs:
            path = root / f"athlete_{record['season']}_{record['player_id']}.json"
            if not path.exists():
                continue
            meta = source_metadata(path, sources)
            expected = ("https://sports.core.api.espn.com/v2/sports/football/leagues/college-football/seasons/"
                        f"{record['season']}/athletes/{record['player_id']}")
            if meta["url"] != expected:
                raise ValueError(f"Candidate identity URL mismatch: {path}")
            saved = json.loads(path.read_text())
            if saved["http_status"] not in (200, 204, 404):
                raise ValueError(f"Unsuccessful cached identity candidate: {path}")
            identity = saved["record"] if saved["http_status"] == 200 else None
            if saved["http_status"] == 200 and not isinstance(identity, dict):
                raise ValueError(f"Invalid cached identity candidate: {path}")
            if identity is not None and str(identity["id"]) != record["player_id"]:
                raise ValueError(f"Candidate identity collision: {path}")
            record["candidate_identity_sources"].append({"source_path": str(path), "accepted_crosswalk": False,
                                                         "original_name": identity.get("fullName") if identity else None,
                                                         "team_ref": identity["team"].get("$ref") if identity and identity.get("team") else None})
    # Compute this after visiting every school for an athlete-season.
    for record in records:
        record["multi_school_season"] = len(player_schools[(record["season"], record["player_id"])]) > 1
    school_rows = []
    for (year, school), players in sorted(groups.items()):
        candidate_games = []
        for horizon, games in schedules[year].items():
            for game in games:
                if school in (game["homeTeam"], game["awayTeam"]):
                    candidate_games.append({k: game[k] for k in ("id", "seasonType", "completed", "startDate",
                                                                 "homeTeam", "awayTeam", "homeClassification", "awayClassification")})
        regular = schedules[year].get("regular")
        review_reasons = ["conference_championship_scope_not_adjudicated"]
        if regular is None:
            review_reasons.append("missing_regular_schedule")
        elif not any(g["completed"] and school in (g["homeTeam"], g["awayTeam"]) for g in regular):
            review_reasons.append("school_absent_from_completed_fbs_schedule_check_classification")
        if "postseason" not in schedules[year]:
            review_reasons.append("missing_postseason_schedule")
        if year == 2020:
            review_reasons.append("shortened_2020_schedule_requires_review")
        school_rows.append({"school": school, "season": year, "player_requests": len(players),
                            "player_ids": sorted(r["player_id"] for r in players), "candidate_games": candidate_games,
                            "provider_completed_regular_game_ids": None if regular is None else sorted(
                                g["id"] for g in regular if g["completed"] and school in (g["homeTeam"], g["awayTeam"])),
                            "classification_status": "unreviewed_provider_scope", "accepted_game_ids": None,
                            "excluded_postseason_game_ids": None, "official_report_url": None,
                            "schedule_review_reasons": review_reasons})
    review = json.loads(review_path.read_text())
    conflicts = [{**c, "regular_season_resolution": "unknown_pending_identity_and_horizon_review"}
                 for c in review["conflicts"] if 2011 <= c["season"] <= 2024]
    coverage = Counter()
    for record in records:
        for use in record["uses"]:
            label = "complete_production_pair" if all(use["observed_mask"]) else "partial_or_unknown_production"
            coverage[(use["season"], use["position"], use["cohort"], use["role"], label)] += 1
    exclusions = Counter((r["cohort"], r["outcome_year"], reason)
                         for r in tables["review.jsonl"] for reason in r["reasons"])
    report = {"dataset_version": "regular-season-participation-inventory-v1", "status": "inventory_only_audit_pending",
              "base_manifest_sha256": digest(dataset_dir / "manifest.json"),
              "input_tables": {name: {"path": str(dataset_dir / name), "sha256": digest(dataset_dir / name)} for name in tables},
              "source_seasons": sorted(schedules), "examples": dict(sorted(Counter(r["cohort"] for r in tables["source.jsonl"]).items())),
              "player_school_seasons": len(records), "unresolved_history_slots": len(unresolved),
              "school_seasons": len(school_rows), "verified_gp_rows": 0,
              "coverage_unit": "example slots; unique player/school/seasons are counted separately",
              "coverage": [{"season": k[0], "position": k[1], "cohort": k[2], "role": k[3], "label_status": k[4],
                            "source_tier": "unknown", "slots": v, "verified_gp": 0} for k, v in sorted(coverage.items())],
              "original_exclusions": [{"cohort": k[0], "outcome_year": k[1], "reason": k[2], "rows": v} for k, v in sorted(exclusions.items())],
              "request_estimate": {"official_school_season_reports_if_one_sufficient": len(school_rows),
                                   "per_player_season_alternative": len(records),
                                   "additional_cfbd_schedule_requests": sum(not r["cached"] for r in schedule_requests),
                                   "cfbd_monthly_project_limit": 3000, "current_cfbd_remaining": None,
                                   "batch_fetch_authorized_by_inventory": False,
                                   "note": "Report count is a lower bound; discovery, postseason and independent validation may need more requests."},
              "known_conflicts": {"path": str(review_path), "sha256": digest(review_path), "records": conflicts},
              "gates": {"source_review_and_game_classification_frozen": False,
                        "coverage_acceptance_rules_frozen_before_model_errors": False, "participation_audit_passed": False},
              "pending": ["Establish official school/source IDs and exact athlete crosswalks.",
                          "Audit original numerator game sets, including championships, FCS opponents, cancellations and 2020.",
                          "Freeze sample selection, sample size, coverage/discrepancy thresholds and conflict resolution.",
                          "Collect and independently validate participation before accepting GP or rate labels.",
                          "Check every required fold/position for sufficient nondegenerate support.",
                          "Review original label-qualified cohort exclusions before claiming unconditional GP coverage."],
              "new_api_requests": 0, "test_2025_requested_or_scored": False, "script_sha256": digest(Path(__file__))}
    output_dir.mkdir(parents=True)
    write_jsonl(output_dir / "participation_inventory.jsonl", records)
    write_jsonl(output_dir / "unresolved_history.jsonl", unresolved)
    write_jsonl(output_dir / "school_seasons.jsonl", school_rows)
    write_jsonl(output_dir / "schedule_requests.jsonl", schedule_requests)
    write_json(output_dir / "sources.json", sorted(sources.values(), key=lambda s: s["path"]))
    report["outputs"] = {p.name: {"sha256": digest(p), "bytes": p.stat().st_size} for p in sorted(output_dir.iterdir())}
    write_json(output_dir / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/processed/phase1"))
    parser.add_argument("--cfbd-dir", type=Path, default=Path("data/raw/cfbd"))
    parser.add_argument("--exposure-dirs", type=Path, nargs="+", default=[Path("data/raw/espn_exposure"), Path("data/raw/espn_rate_targets")])
    parser.add_argument("--source-review", type=Path, default=Path("config/player_exposure_source_review.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/regular_season_participation/inventory-v1"))
    args = parser.parse_args()
    report = build(args.dataset_dir, args.cfbd_dir, args.exposure_dirs, args.source_review, args.output_dir)
    print(json.dumps({k: report[k] for k in ("status", "examples", "player_school_seasons", "school_seasons", "unresolved_history_slots", "request_estimate")}, indent=2))


if __name__ == "__main__":
    main()
