"""Collect/audit reserved players' pre-cutoff histories without opening test outcomes.

Uses the frozen official participation parsers and rules unchanged. The final artifact
contains only the 592 reserved examples, with every outcome still masked; it is an
input overlay, not a replacement training dataset or a model-evaluation command.
"""

import argparse
import contextlib
import copy
import json
import math
import shutil
from unittest.mock import patch
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import build_rate_dataset as rates
import participation_labels as labels
import participation_report as reporting


CONFIG = Path("config/reserved_history_audit.json")
HELPERS = [Path("scripts") / name for name in (
    "participation_labels.py", "official_participation.py", "participation_report.py", "build_rate_dataset.py")]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sealed(row):
    if (row["outcome_label_reserved"] is not True or row["totals"] != [None, None]
            or row["totals_mask"] != [False, False] or row["games_played"] is not None
            or row["games_mask"] is not False or row["rates"] != [None, None]
            or row["rate_mask"] != [False, False] or row["rate_pair"] is not False):
        raise ValueError("Reserved outcome is not sealed")


def load_inputs(config_path):
    config = json.loads(config_path.read_text())
    if config["reserved_year"] != 2025 or config["history_years"] != [2022, 2023, 2024]:
        raise ValueError("Only the frozen 2025 pre-cutoff history scope is supported")
    dataset = Path(config["dataset_dir"])
    for path, expected in [(dataset / "manifest.json", config["dataset_manifest_sha256"]),
                           (Path(config["base_labels"]), config["base_labels_sha256"]),
                           (labels.ACCEPTANCE, config["acceptance_sha256"]),
                           (labels.SOURCES, config["sources_sha256"])]:
        if labels.digest(path) != expected:
            raise ValueError(f"Pinned input changed: {path}")
    if config.get("prior_attempt") and labels.digest(config["prior_attempt"]) != config["prior_attempt_sha256"]:
        raise ValueError("Pinned prior history attempt changed")
    manifest = json.loads((dataset / "manifest.json").read_text())
    for name in ("source.jsonl", "flat.jsonl"):
        if labels.digest(dataset / name) != manifest["outputs"][name]["sha256"]:
            raise ValueError(f"Redacted dataset changed: {name}")
    rows = []
    for row in labels.read_jsonl(dataset / "source.jsonl"):
        if row["outcome_year"] == config["reserved_year"]:
            sealed(row)
            rows.append(row)
    if len(rows) != config["expected_examples"]:
        raise ValueError("Reserved example count changed")
    base = rates.label_index(labels.read_jsonl(config["base_labels"]), 14)
    if any(key[2] > 2024 for key in base):
        raise ValueError("Base participation table contains a sealed season")
    return config, manifest, rows, base


def inventory_rows(rows, base):
    records, unresolved, ids = {}, [], set()
    for row in rows:
        sealed(row)
        if (row["cohort"] != "transfer" or row["outcome_year"] != 2025
                or row["cutoff"] != "2025-08-01T00:00:00Z" or row["example_id"] in ids):
            raise ValueError("Invalid/duplicate reserved example or cutoff")
        ids.add(row["example_id"])
        if [(h["year"], h["season_offset"]) for h in row["history"]] != [(2022, -3), (2023, -2), (2024, -1)]:
            raise ValueError("Expected three pre-cutoff calendar slots")
        for slot in row["history"]:
            values, masks = slot["values"], slot["observed_mask"]
            if len(values) != 2 or len(masks) != 2 or any(type(m) is not bool for m in masks) \
                    or masks != [v is not None for v in values]:
                raise ValueError("Invalid history production/masks")
            if any(v is not None and (isinstance(v, bool) or not math.isfinite(v)) for v in values) \
                    or values[0] is not None and (values[0] < 0 or values[0] != int(values[0])):
                raise ValueError("Invalid history production values")
            use = {"example_id": row["example_id"], "cohort": "transfer", "outcome_year": 2025,
                   "cutoff": row["cutoff"], "role": "history", "season": slot["year"],
                   "position": row["position"], "values": values, "observed_mask": masks,
                   "production_sources": slot["sources"], "identity_sources": slot["sources"][:1]}
            if slot["school"] is None or not slot["roster_verified"]:
                if any(masks):
                    raise ValueError("Unverified school carries observed production")
                unresolved.append({"player_id": row["player_id"], "school": slot["school"],
                                   "reason": "unverified_history_school", **use})
                continue
            key = (row["player_id"], slot["school"], slot["year"])
            if key in records:
                raise ValueError(f"Duplicate player/school/season in reserved histories: {key}")
            names = list(base[key]["original_names"]) if key in base else []
            if row["player_name"] not in names:
                names.append(row["player_name"])
            records[key] = {"player_id": key[0], "school": key[1], "season": key[2],
                            "original_names": names, "uses": [use], "reported_gp_claims": []}
    return sorted(records.values(), key=lambda r: (r["season"], r["school"], r["player_id"])), unresolved


def inventory(config_path):
    config, manifest, rows, base = load_inputs(config_path)
    out = Path(config["inventory_dir"])
    if out.exists():
        raise FileExistsError(f"Use a new inventory: {out}")
    records, unresolved = inventory_rows(rows, base)
    groups = defaultdict(list)
    for record in records:
        groups[(record["school"], record["season"])].append(record["player_id"])
    out.mkdir(parents=True)
    labels.write_jsonl(out / "participation_inventory.jsonl", records)
    labels.write_jsonl(out / "unresolved_history.jsonl", unresolved)
    labels.write_jsonl(out / "school_seasons.jsonl", [
        {"school": s, "season": y, "player_ids": sorted(players), "player_requests": len(players)}
        for (s, y), players in sorted(groups.items(), key=lambda item: (item[0][1], item[0][0]))])
    prerequisites = [labels.CFBD / name for y in config["history_years"] for name in (
        f"roster_{y}.json", f"games_{y}_seasonType_regular_classification_fbs.json",
        f"games_{y}_seasonType_postseason_classification_fbs.json")]
    report = {"contract_version": config["contract_version"], "config_sha256": labels.digest(config_path),
              "examples": len(rows), "history_slots": 3 * len(rows), "inventoried_records": len(records),
              "unresolved_school_slots": len(unresolved), "school_seasons": len(groups),
              "not_in_base_inventory": sum((r["player_id"], r["school"], r["season"]) not in base for r in records),
              "inputs": {str(p): labels.digest(p) for p in prerequisites},
              "outputs": {n: labels.digest(out / n) for n in (
                  "participation_inventory.jsonl", "unresolved_history.jsonl", "school_seasons.jsonl")},
              "cfbd_requests": 0, "test_2025_outcomes_accessed": False, "test_2025_evaluated": False}
    write_json(out / "report.json", report)
    print(json.dumps(report, indent=2))


def evidence_args(config):
    return argparse.Namespace(inventory_dir=Path(config["inventory_dir"]), raw_dir=Path(config["raw_dir"]),
                              output_dir=Path(config["evidence_dir"]), schools=None, seasons=[2022, 2023, 2024],
                              workers=config["workers"], retry_errors=False, include_reported=False)


def checked_inventory(config_path):
    config, manifest, rows, base = load_inputs(config_path)
    directory = Path(config["inventory_dir"])
    report = json.loads((directory / "report.json").read_text())
    if report["config_sha256"] != labels.digest(config_path):
        raise ValueError("History collection contract changed")
    for name, expected in report["outputs"].items():
        if labels.digest(directory / name) != expected:
            raise ValueError(f"History inventory changed: {name}")
    for name, expected in report["inputs"].items():
        if labels.digest(name) != expected:
            raise ValueError(f"Cached prerequisite changed: {name}")
    declaration = Path(config["evidence_dir"]) / "validation_contract.json"
    if declaration.exists():
        frozen = json.loads(declaration.read_text())
        if frozen["config_sha256"] != labels.digest(config_path) or frozen["sample_sha256"] != labels.digest(
                declaration.with_name("validation_sample.jsonl")):
            raise ValueError("Frozen validation sample/contract changed")
        for name, expected in frozen["helpers"].items():
            if labels.digest(name) != expected:
                raise ValueError(f"Frozen participation implementation changed: {name}")
        for name, expected in frozen.get("protocol_scripts", {}).items():
            if labels.digest(name) != expected:
                raise ValueError(f"Frozen history audit implementation changed: {name}")
    return config, manifest, rows, base


def select_validation(config_path):
    config, _, _, _ = checked_inventory(config_path)
    args = evidence_args(config)
    sample = args.output_dir / "validation_sample.jsonl"
    if sample.exists():
        raise FileExistsError("Validation sample is already frozen")
    groups = labels.read_jsonl(args.inventory_dir / "school_seasons.jsonl")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    labels.write_jsonl(sample, [{"school": r["school"], "season": r["season"]} for r in groups])
    selection = {"school_seasons": len(groups), "method": "exhaustive before collection", "top_ups": []}
    write_json(args.output_dir / "validation_contract.json", {
        "config_sha256": labels.digest(config_path), "sample_sha256": labels.digest(sample),
        "helpers": {str(p): labels.digest(p) for p in HELPERS},
        "protocol_scripts": ({str(p): labels.digest(p) for p in
                              (Path(__file__), Path("scripts/history_name_aliases.py"))}
                             if config.get("name_alias_rule") else {}),
        "selected_at": datetime.now(timezone.utc).isoformat(), "selection": selection})
    if config.get("collection_ledger_source"):
        source = Path(config["collection_ledger_source"])
        if labels.digest(source) != config["collection_ledger_source_sha256"]:
            raise ValueError("Pinned transport-recovery ledger changed")
        attempts = json.loads(source.read_text())
        if not attempts or any(a["status"] != "complete" for a in attempts):
            raise ValueError("Transport recovery must complete before its offline rebuild")
        shutil.copy2(source, args.output_dir / "collection.json")
    print(json.dumps(selection, indent=2))


def seed_cache(config_path):
    config, _, _, _ = checked_inventory(config_path)
    source, out = labels.op.RAW_DIR, Path(config["raw_dir"])
    if out.exists():
        raise FileExistsError(f"Use a new isolated raw cache: {out}")
    out.mkdir(parents=True)
    counts = Counter()
    for meta in sorted(source.glob("*/*.json")):
        body = meta.with_suffix(".html.gz")
        paths = [meta] + ([body] if body.exists() else [])
        if any(getattr(p.stat(), "st_flags", 0) & 0x40000000 for p in paths):
            counts["cloud_pairs_not_read"] += 1
            continue
        if not body.exists() and json.loads(meta.read_text()).get("http_status") == 200:
            counts["incomplete_pairs_not_copied"] += 1
            continue
        for path in paths:
            target = out / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
        counts["available_pairs_copied"] += 1
    write_json(out / "seed_report.json", {"source": str(source), "counts": dict(counts), "source_cache_modified": False})
    print(json.dumps(dict(counts)))


def collect(config_path, stage, retry_errors, workers=None):
    config, _, _, _ = checked_inventory(config_path)
    if config.get("offline_only"):
        raise ValueError("This name-audit revision is offline only; no source requests are authorized")
    args = evidence_args(config)
    if workers is not None:
        if not 1 <= workers <= 24:
            raise ValueError("Collection workers must be between 1 and the existing collector's default of 24")
        args.workers = workers
    if not (args.output_dir / "validation_contract.json").exists():
        raise ValueError("Freeze the validation sample before collection")
    ledger_path = args.output_dir / "collection.json"
    attempts = json.loads(ledger_path.read_text()) if ledger_path.exists() else []
    if retry_errors and any(a["retry_errors"] for a in attempts):
        raise ValueError("The single explicit HTTP-error retry pass has already been used")
    attempt = {"stage": stage, "retry_errors": retry_errors, "status": "running", "requests": [],
               "workers": args.workers,
               "script_sha256": labels.digest(Path(__file__)),
               "started_at": datetime.now(timezone.utc).isoformat()}
    attempts.append(attempt)
    write_json(ledger_path, attempts)
    fetch = labels.op.fetch

    def logged_fetch(url, user_agent, min_interval, raw_dir=labels.op.RAW_DIR, reuse=True):
        if Path(raw_dir) != args.raw_dir:
            raise ValueError("Collection attempted to write outside its isolated cache")
        cached = labels.op.raw_paths(url, raw_dir)[1].exists()
        request = {"url": url, "network_request": not (reuse and cached), "state": "started"}
        attempt["requests"].append(request)
        if cached and not reuse:
            saved = json.loads(labels.op.raw_paths(url, raw_dir)[1].read_text())
            proxy_recovery = (config.get("recover_sandbox_proxy_failures") is True
                              and saved.get("http_status") is None
                              and "Tunnel connection failed: 403 Forbidden" in saved.get("error", ""))
            if saved.get("http_status") in (401, 403, 404) or (
                    "403 Forbidden" in saved.get("error", "") and not proxy_recovery):
                reuse = True
                request.update(network_request=False, retry_skipped="access denial or unavailable URL")
        meta, html = fetch(url, user_agent, min_interval, raw_dir, reuse)
        request.update(state="complete", http_status=meta.get("http_status"), sha256=meta.get("sha256"),
                       retrieved_at=meta.get("retrieved_at"))
        return meta, html

    args.stage, args.retry_errors = stage, retry_errors
    labels.op.fetch = logged_fetch
    try:
        labels.collect(args)
        attempt["status"] = "complete"
    except BaseException as exc:
        attempt.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        labels.op.fetch = fetch
        attempt["finished_at"] = datetime.now(timezone.utc).isoformat()
        attempt["requests"].sort(key=lambda r: r["url"])
        attempt["network_requests"] = sum(r["network_request"] for r in attempt["requests"])
        write_json(ledger_path, attempts)


def build_evidence(config_path):
    config, _, _, _ = checked_inventory(config_path)
    args = evidence_args(config)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with alias_protocol(config) as alias_checks:
        evidence = labels.build(args)
        zero_checks = audit_zero_production(args.raw_dir, evidence[2])
    reporting.write_outputs(args, *evidence)
    labels.write_jsonl(args.output_dir / "zero_gp_audit.jsonl", zero_checks)
    if config.get("name_alias_rule"):
        labels.write_jsonl(args.output_dir / "name_alias_audit.jsonl", alias_checks)
    path = args.output_dir / "report.json"
    report = json.loads(path.read_text())
    report.update(version="reserved-history-participation-v1", config_sha256=labels.digest(config_path),
                  scope="2022-2024 histories only; not a replacement training participation table",
                  test_2025_outcomes_accessed=False, test_2025_evaluated=False)
    report["outputs"]["zero_gp_audit.jsonl"] = labels.digest(args.output_dir / "zero_gp_audit.jsonl")
    if config.get("name_alias_rule"):
        report["outputs"]["name_alias_audit.jsonl"] = labels.digest(args.output_dir / "name_alias_audit.jsonl")
    write_json(path, report)


@contextlib.contextmanager
def alias_protocol(config):
    """Apply an explicitly versioned exact-name repair without changing frozen helper files."""
    if not config.get("name_alias_rule"):
        yield []
        return
    import history_name_aliases as aliases
    if config["name_alias_rule"] != aliases.RULE:
        raise ValueError("Unknown exact-name normalization rule")
    allowed = {tuple(k) for k in config["expected_alias_keys"]}
    inventory = defaultdict(list)
    for record in labels.read_jsonl(Path(config["inventory_dir"]) / "participation_inventory.jsonl"):
        if (record["player_id"], record["school"], record["season"]) in allowed:
            inventory[(record["school"], record["season"])].append(record)
    rosters = {y: json.loads((labels.CFBD / f"roster_{y}.json").read_text())["records"] for y in config["history_years"]}
    school_season, parse_season = labels.school_season, labels.parse_any_season
    checks = {}

    def audited_school_season(row, *args, **kwargs):
        changes = []

        def parse(html, kind="sidearm"):
            official = parse_season(html, kind)
            if not official or "error" in official:
                return official
            if not any("|" in p["name"] for p in official["players"]):
                return official
            normalized, found = aliases.normalize(official, inventory[(row["school"], row["season"])],
                                                  [r for r in rosters[row["season"]] if r["team"] == row["school"]],
                                                  ignore_unrequested=True)
            changes.extend(found)
            return normalized

        with patch.object(labels, "parse_any_season", parse):
            result = school_season(row, *args, **kwargs)
        for change in changes:
            change.update(school=row["school"], season=row["season"], official_source=result[0]["season_source"])
            checks[(row["school"], row["season"], change["player_id"])] = change
        return result

    with patch.object(labels, "school_season", audited_school_season):
        yield_list = []
        yield yield_list
        yield_list.extend(checks[k] for k in sorted(checks))


def audit_zero_production(raw_dir, records):
    """Check all official production categories even when a history's CFBD stats are unknown."""
    cfg = json.loads(labels.SOURCES.read_text())
    checks = []
    for record in records:
        if record["label_status"] != "accepted" or record["games_played"] != 0:
            continue
        if record["evidence"]["game_level_gp"] != 0:
            raise ValueError("Zero GP lacks complete regular-season game-level evidence")
        group = {k: record[k] for k in ("school", "season")}
        summary, ctx, _ = labels.school_season(group, cfg, raw_dir, labels.cfbd_games(record["season"]))
        if summary["status"] != "horizon_accepted":
            raise ValueError("Zero-GP source horizon changed during the audit")
        player, = [p for p in ctx["official"]["players"] if p["name"] == record["identity"]["official_name"]]
        totals = [t for t in ctx["official"]["totals"] if labels.same_person(t, player)]
        postseason = []
        for game in ctx["excluded"]:
            hit = labels.match_box_player([player], ctx["boxes"][game["index"]])
            if hit == "ambiguous":
                raise ValueError("Zero-GP production audit has an ambiguous postseason identity")
            postseason.append(hit[0] if hit else None)
        production = {category: labels.official_regular_totals(totals, postseason, category, ctx["official"])
                      for category in ("passing", "rushing", "receiving")}
        if any(value is not None and any(value[0]) for value in production.values()):
            raise ValueError(f"Zero GP contradicts official production: {group} {record['player_id']}")
        checks.append({"player_id": record["player_id"], **group, "game_level_gp": 0,
                       "official_regular_production": production,
                       "cfbd_masks": [u["observed_mask"] for u in record["uses"]]})
    return checks


def overlay(rows, evidence, base):
    index = rates.label_index(evidence, 14)
    output = []
    for original in rows:
        row = copy.deepcopy(original)
        for slot in row["history"]:
            if slot["school"] is None or not slot["roster_verified"]:
                continue
            key = (row["player_id"], slot["school"], slot["year"])
            record = index[key]
            use = rates.use_of(record, row["example_id"], "history")
            if use is None or use["values"] != slot["values"] or use["observed_mask"] != slot["observed_mask"]:
                raise ValueError(f"Evidence does not match the exact history use: {key}")
            previous = base.get(key)
            if previous and previous["label_status"] == "accepted" and (
                    record["label_status"] != "accepted" or previous["games_played"] != record["games_played"]):
                raise ValueError(f"Previously accepted history GP changed; review required: {key}")
            if record["verification_tier"] == "statcrew_game_level":
                raise ValueError("StatCrew remains disabled")
            gp, tier, status, _ = rates.games_label(record)
            slot.update(games_played=gp, games_mask=gp is not None, games_tier=tier, games_status=status)
            slot["rates"], slot["rate_mask"] = rates.rates(slot["values"], slot["observed_mask"], gp)
        sealed(row)
        output.append(row)
    return output


def coverage(rows):
    counts = defaultdict(Counter)
    depths = Counter()
    for row in rows:
        depths[str(sum(s["games_mask"] for s in row["history"]))] += 1
        for slot in row["history"]:
            for group in ("all", f"offset:{slot['season_offset']}", f"year:{slot['year']}",
                          f"position:{row['position']}", f"tier:{slot['games_tier']}", f"status:{slot['games_status']}"):
                counts[group]["slots"] += 1
                counts[group]["accepted_gp"] += slot["games_mask"]
                counts[group]["complete_rate_pair"] += all(slot["rate_mask"])
    return {"slots": {k: dict(v) for k, v in sorted(counts.items())}, "examples_by_gp_history_depth": dict(sorted(depths.items()))}


def audited_evidence(config_path, config):
    evidence_dir = Path(config["evidence_dir"])
    if not (evidence_dir / "validation_contract.json").exists():
        raise ValueError("Validation sample was not frozen")
    report = json.loads((evidence_dir / "report.json").read_text())
    if report["config_sha256"] != labels.digest(config_path):
        raise ValueError("Evidence belongs to another history contract")
    for name, expected in report["outputs"].items():
        if labels.digest(evidence_dir / name) != expected:
            raise ValueError(f"Participation evidence changed: {name}")
    validation = report["validation"]
    if not validation or not validation["support_met"] or not validation["agreement_met"]:
        raise ValueError("History validation support/agreement gate failed; no overlay published")
    if not {"labels.jsonl", "zero_gp_audit.jsonl"} <= report["outputs"].keys():
        raise ValueError("Missing required zero-GP production audit")
    if config.get("name_alias_rule"):
        if "name_alias_audit.jsonl" not in report["outputs"]:
            raise ValueError("Missing required exact-name alias audit")
        alias_checks = labels.read_jsonl(evidence_dir / "name_alias_audit.jsonl")
        keys = {(r["player_id"], r["school"], r["season"]) for r in alias_checks}
        if len(alias_checks) != len(keys) or keys != {tuple(k) for k in config["expected_alias_keys"]}:
            raise ValueError("Exact-name alias audit differs from the declared affected records")
        with alias_protocol(config) as replay:
            for row in alias_checks:
                labels.school_season(row, json.loads(labels.SOURCES.read_text()), Path(config["raw_dir"]),
                                     labels.cfbd_games(row["season"]))
        if alias_checks != replay:
            raise ValueError("Exact-name alias audit does not reproduce from raw sources")
    records = labels.read_jsonl(evidence_dir / "labels.jsonl")
    zero_checks = labels.read_jsonl(evidence_dir / "zero_gp_audit.jsonl")
    key = lambda r: (r["player_id"], r["school"], r["season"])
    expected = {key(r) for r in records if r["label_status"] == "accepted" and r["games_played"] == 0}
    if len(zero_checks) != len(expected) or {key(r) for r in zero_checks} != expected:
        raise ValueError("Zero-GP production audit does not cover exactly the accepted zero-GP records")
    for record in zero_checks:
        production = record["official_regular_production"]
        if record["game_level_gp"] != 0 or set(production) != {"passing", "rushing", "receiving"} \
                or any(v is not None and any(v[0]) for v in production.values()):
            raise ValueError("Zero-GP production audit contains contradictory or incomplete evidence")
    return records


def readiness(config_path):
    """Record audit results and publication blockers without publishing model inputs."""
    config, _, rows, base = checked_inventory(config_path)
    evidence = Path(config["evidence_dir"])
    records = audited_evidence(config_path, config)
    changes = []
    for record in records:
        key = (record["player_id"], record["school"], record["season"])
        previous = base.get(key)
        if previous and previous["label_status"] == "accepted" and (
                record["label_status"] != "accepted" or record["games_played"] != previous["games_played"]):
            changes.append({"player_id": key[0], "school": key[1], "season": key[2],
                            "previous_gp": previous["games_played"], "current_gp": record["games_played"],
                            "current_status": record["label_status"]})
    # Empty base intentionally bypasses the publication-only consistency guard for
    # coverage bookkeeping. These rows are never written as model inputs.
    audited_rows = overlay(rows, records, {})
    attempts = json.loads((evidence / "collection.json").read_text())
    report = json.loads((evidence / "report.json").read_text())
    result = {"scope": "audit bookkeeping only; no model-input overlay published",
              "config_sha256": labels.digest(config_path), "script_sha256": labels.digest(Path(__file__)),
              "evidence_report_sha256": labels.digest(evidence / "report.json"),
              "collection_ledger_sha256": labels.digest(evidence / "collection.json"),
              "coverage_before": coverage(rows), "coverage_audited": coverage(audited_rows),
              "validation": report["validation"], "previously_accepted_changes": changes,
              "newly_accepted_records": sum(r["label_status"] == "accepted" and (
                  (r["player_id"], r["school"], r["season"]) not in base
                  or base[(r["player_id"], r["school"], r["season"])]["label_status"] != "accepted") for r in records),
              "record_statuses": dict(Counter(r["label_status"] for r in records)),
              "completed_network_requests": config.get("prior_completed_network_requests", 0)
                                            + sum(a["network_requests"] for a in attempts),
              "interrupted_inflight_requests_unknown": config.get("prior_interrupted_requests_unknown", False)
                                                       or any(a.get("in_flight_request_count_unknown") for a in attempts),
              "overlay_ready": not changes, "development_dataset_unchanged": True,
              "test_2025_outcomes_accessed": False, "test_2025_evaluated": False}
    write_json(evidence / "readiness.json", result)
    print(json.dumps(result, indent=2))


def finalize(config_path):
    config, _, rows, base = checked_inventory(config_path)
    evidence_dir = Path(config["evidence_dir"])
    result = overlay(rows, audited_evidence(config_path, config), base)
    out = Path(config["output_dir"])
    if out.exists():
        raise FileExistsError(f"Use a new input overlay: {out}")
    masks = {r["example_id"]: r["destination_mask"] for r in
             labels.read_jsonl(Path(config["dataset_dir"]) / "flat.jsonl") if r["outcome_year"] == 2025}
    pairs = [rates.views(r, masks[r["example_id"]]) for r in result]
    out.mkdir(parents=True)
    rates.write_jsonl(out / "source.jsonl", result)
    rates.write_jsonl(out / "flat.jsonl", [p[0] for p in pairs])
    rates.write_jsonl(out / "sequence.jsonl", [p[1] for p in pairs])
    write_json(out / "manifest.json", {
        "artifact_version": config["contract_version"], "scope": "reserved input overlay only; not a training dataset",
        "config_sha256": labels.digest(config_path), "base_dataset_manifest_sha256": config["dataset_manifest_sha256"],
        "evidence_report_sha256": labels.digest(evidence_dir / "report.json"),
        "validation_sample_sha256": labels.digest(evidence_dir / "validation_sample.jsonl"),
        "validation_contract_sha256": labels.digest(evidence_dir / "validation_contract.json"),
        "collection_ledger_sha256": labels.digest(evidence_dir / "collection.json"),
        "script_sha256": labels.digest(Path(__file__)), "examples": len(result),
        "coverage_before": coverage(rows), "coverage_after": coverage(result),
        "outputs": {n: labels.digest(out / n) for n in ("source.jsonl", "flat.jsonl", "sequence.jsonl")},
        "development_dataset_unchanged": True, "base_participation_waivers_extended": False,
        "test_2025_outcomes_accessed": False, "test_2025_evaluated": False})
    print(json.dumps({"examples": len(result), "coverage_before": coverage(rows), "coverage_after": coverage(result)}, indent=2))


def verify(config_path):
    config, _, rows, base = checked_inventory(config_path)
    out = Path(config["output_dir"])
    manifest = json.loads((out / "manifest.json").read_text())
    evidence = Path(config["evidence_dir"])
    expected = {"config_sha256": labels.digest(config_path), "base_dataset_manifest_sha256": config["dataset_manifest_sha256"],
                "evidence_report_sha256": labels.digest(evidence / "report.json"),
                "validation_sample_sha256": labels.digest(evidence / "validation_sample.jsonl"),
                "validation_contract_sha256": labels.digest(evidence / "validation_contract.json"),
                "collection_ledger_sha256": labels.digest(evidence / "collection.json"),
                "script_sha256": labels.digest(Path(__file__))}
    if any(manifest[k] != v for k, v in expected.items()):
        raise ValueError("Published history overlay provenance changed")
    for name, digest in manifest["outputs"].items():
        if labels.digest(out / name) != digest:
            raise ValueError(f"Published history overlay changed: {name}")
    result = overlay(rows, audited_evidence(config_path, config), base)
    if result != labels.read_jsonl(out / "source.jsonl"):
        raise ValueError("History evidence does not reproduce the source overlay")
    masks = {r["example_id"]: r["destination_mask"] for r in
             labels.read_jsonl(Path(config["dataset_dir"]) / "flat.jsonl") if r["outcome_year"] == 2025}
    pairs = [rates.views(r, masks[r["example_id"]]) for r in result]
    if ([p[0] for p in pairs] != labels.read_jsonl(out / "flat.jsonl")
            or [p[1] for p in pairs] != labels.read_jsonl(out / "sequence.jsonl")
            or manifest["coverage_after"] != coverage(result)):
        raise ValueError("History flat/sequence views or coverage do not reproduce")
    print(f"Verified {len(result)} history-only examples; outcomes remain sealed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inventory", "seed-cache", "build", "select-validation", "collect", "audit", "finalize", "verify"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--stage", choices=("seasons", "postseason", "game_level"), default="seasons")
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--workers", type=int, help="Cross-domain workers (1–24); per-domain spacing is unchanged")
    args = parser.parse_args()
    if args.command in ("inventory", "seed-cache", "build", "audit", "finalize", "verify", "select-validation"):
        {"inventory": inventory, "build": build_evidence, "finalize": finalize,
         "seed-cache": seed_cache, "select-validation": select_validation, "verify": verify,
         "audit": readiness}[args.command](args.config)
    else:
        collect(args.config, args.stage, args.retry_errors, args.workers)


if __name__ == "__main__":
    main()
