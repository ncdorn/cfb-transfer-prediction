"""Portal arrivals/departures by team, position group and year, joined to transfer examples. Offline.

Portal-only counts from cached CFBD /player/portal snapshots. Only entries dated before the August 1 cutoff
count. Destination knowledge by the cutoff is unverified (CFBD destinations may be filled in later), so
arrivals carry the same retrospective caveat as the existing destination context. Re-entries
(origin == destination) are not movement. Records repeating a (name, origin) within a portal year are one move.
"""

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from build_phase1_dataset import Snapshots
from phase0_audit import normalized_name


CONFIG = Path("config/portal_movement.json")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def group_index(position_groups):
    index = {}
    for group, positions in position_groups.items():
        for position in positions:
            if position in index:
                raise ValueError(f"Portal position mapped twice: {position}")
            index[position] = group
    return index


def moves(records, year, groups):
    """Pre-cutoff portal records -> one entry per (normalized name, origin); counts of what was dropped.

    Re-entries (origin == destination) are kept, flagged, so transfer examples can be matched; they never count."""
    cutoff = datetime(year, 8, 1, tzinfo=timezone.utc)
    dropped = Counter()
    by_key = defaultdict(list)
    for r in records:
        if r["season"] != year:
            raise ValueError(f"Unexpected portal season {r['season']} in {year}")
        if not r.get("transferDate"):
            raise ValueError(f"Portal record lacks a date: {r}")
        if r.get("position") not in groups:
            raise ValueError(f"Unmapped portal position {r.get('position')!r}: {r}")
        if datetime.fromisoformat(r["transferDate"].replace("Z", "+00:00")) >= cutoff:
            dropped["on_or_after_cutoff"] += 1
            continue
        by_key[(normalized_name(r["firstName"], r["lastName"]), r["origin"])].append(r)
    result = []
    for (name, origin), entries in sorted(by_key.items()):
        destinations = {r["destination"] for r in entries if r.get("destination")}
        if len(destinations) > 1:
            raise ValueError(f"Conflicting destinations for {name} from {origin} in {year}: {destinations}")
        destination = next(iter(destinations), None)
        if len(entries) > 1:
            dropped["collapsed_repeat_records"] += len(entries) - 1
        position_groups = {groups[r["position"]] for r in entries}
        if len(position_groups) > 1:
            dropped["ambiguous_position_group"] += 1
            continue
        reentry = destination == origin
        dropped["reentry_origin_equals_destination"] += reentry
        result.append({"year": year, "name": name, "origin": origin, "destination": destination,
                       "group": position_groups.pop(), "reentry": reentry})
    return result, dropped


def team_counts(all_moves):
    """(year, school, group) -> arrivals, departures (all portal exits) and exits with no recorded destination."""
    counts = defaultdict(Counter)
    for m in all_moves:
        if m["reentry"]:
            continue
        counts[(m["year"], m["origin"], m["group"])]["departures"] += 1
        if m["destination"] is None:
            counts[(m["year"], m["origin"], m["group"])]["departures_destination_unknown"] += 1
        else:
            counts[(m["year"], m["destination"], m["group"])]["arrivals"] += 1
    return counts


def arrival_index(all_moves):
    index = defaultdict(list)
    for m in all_moves:
        if m["destination"] is not None:
            index[(m["year"], m["destination"], m["name"])].append(m)
    return index


def fbs_means(counts, fbs, fields):
    """(year, group) -> per-field mean team count over that year's FBS schools (a school with no record counts 0)."""
    means = {}
    for year, schools in fbs.items():
        for group in {g for (y, _, g) in counts if y == year}:
            means[(year, group)] = {f: sum(counts.get((year, s, group), Counter())[f] for s in schools) / len(schools)
                                    for f in fields}
    return means


def example_features(row, arrivals, counts, fields, means):
    """Own-group movement at the destination in the outcome year, excluding the player's own arrival.

    A base-cohort row whose own portal entry is a re-entry was never counted, so nothing is subtracted.
    `relative_values` subtract that year's FBS-wide mean team count for the group (all pre-cutoff entries)."""
    year, school, group = row["outcome_year"], row["school"], row["position"]
    own = arrivals.get((year, school, normalized_name(row["player_name"])), [])
    if len(own) != 1 or own[0]["group"] != group:
        raise ValueError(f"Expected exactly one own {group} portal entry for {row['example_id']}: {own}")
    reentry = own[0]["reentry"]
    current = counts.get((year, school, group), Counter())
    values = {"arrivals": current["arrivals"] - (not reentry), "departures": current["departures"],
              "departures_destination_unknown": current["departures_destination_unknown"]}
    return {"example_id": row["example_id"], "outcome_year": year, "school": school, "position_group": group,
            "origin": own[0]["origin"], "own_entry_reentry": reentry, "values": [values[f] for f in fields],
            "relative_values": [values[f] - means[(year, group)][f] for f in fields], "mask": [True] * len(fields)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    started = time.perf_counter()
    config = json.loads(args.config.read_text())
    base_dir, out_dir = Path(config["base_dataset_dir"]), Path(config["output_dir"])
    manifest = json.loads((base_dir / "manifest.json").read_text())
    if manifest["dataset_version"] != config["base_dataset_version"]:
        raise ValueError("Base dataset version mismatch")
    source_path = base_dir / "source.jsonl"
    if digest(source_path) != manifest["outputs"]["source.jsonl"]["sha256"]:
        raise ValueError("Base source table hash mismatch")

    groups = group_index(config["position_groups"])
    snapshots = Snapshots(Path(config["raw_dir"]))
    all_moves, dropped, fbs = [], {}, {}
    for year in config["portal_years"]:
        records, _ = snapshots.load("/teams/fbs", year)
        fbs[year] = {r["school"] for r in records}
        records, _ = snapshots.load("/player/portal", year)
        current, dropped[str(year)] = moves(records, year, groups)
        all_moves.extend(current)
    counts = team_counts(all_moves)

    with source_path.open() as stream:
        transfers = [row for row in map(json.loads, stream) if row["cohort"] == "transfer"]
    if {r["outcome_year"] for r in transfers} - set(config["portal_years"]):
        raise ValueError("Transfer outcome years outside the portal snapshots")
    if any(r["school"] not in fbs[r["outcome_year"]] for r in transfers):
        raise ValueError("A transfer destination is not FBS in its outcome year")
    arrivals, means = arrival_index(all_moves), fbs_means(counts, fbs, config["example_fields"])
    features = [example_features(row, arrivals, counts, config["example_fields"], means) for row in transfers]

    out_dir.mkdir(parents=True, exist_ok=True)
    team_rows = [{"year": y, "school": s, "position_group": g, "arrivals": c["arrivals"],
                  "departures": c["departures"], "departures_destination_unknown": c["departures_destination_unknown"]}
                 for (y, s, g), c in sorted(counts.items())]
    outputs = {}
    for name, rows in (("team_counts.jsonl", team_rows), ("example_features.jsonl", features)):
        with (out_dir / name).open("w") as stream:
            for row in rows:
                stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        outputs[name] = {"sha256": digest(out_dir / name), "rows": len(rows)}
    script = Path(__file__)
    by_position = defaultdict(lambda: defaultdict(list))
    for f in features:
        for field, value in zip(config["example_fields"], f["values"]):
            by_position[f["position_group"]][field].append(value)
    result = {
        "version": config["version"], "built_at": datetime.now(timezone.utc).isoformat(),
        "config": config, "config_sha256": digest(args.config), "script_hashes": {str(script): digest(script)},
        "inputs": {str(p): digest(p) for p in (base_dir / "manifest.json", source_path)},
        "sources": snapshots.sources,
        "prediction_cutoff": config["cutoff_rule"],
        "limitations": ["Portal destination knowledge by the cutoff is unverified (retrospective benchmark only).",
                        "Portal-only: non-portal moves are absent; exits without a recorded destination may include "
                        "withdrawals or moves out of football."],
        "schema": {"example_fields": config["example_fields"],
                   "arrivals": "other portal arrivals in the player's position group at the destination",
                   "departures": "portal exits from the destination in that group, with or without a destination",
                   "departures_destination_unknown": "subset of departures with no recorded destination",
                   "relative_values": "values minus that year's mean team count for the group over FBS schools",
                   "key": "example_id, shared by retrospective-v1 and regular-season-rates datasets"},
        "moves": sum(not m["reentry"] for m in all_moves),
        "fbs_group_means": {f"{y}:{g}": m for (y, g), m in sorted(means.items())},
        "base_transfers_with_reentry_own_entry": sum(f["own_entry_reentry"] for f in features), "dropped": dropped, "outputs": outputs,
        "example_summary": {p: {field: {"mean": sum(v) / len(v), "max": max(v), "zeros": v.count(0)}
                                for field, v in body.items()} for p, body in sorted(by_position.items())},
        "build_seconds": time.perf_counter() - started}
    (out_dir / "manifest.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: result[k] for k in ("moves", "base_transfers_with_reentry_own_entry", "dropped", "outputs", "example_summary")}, indent=1))


if __name__ == "__main__":
    main()
