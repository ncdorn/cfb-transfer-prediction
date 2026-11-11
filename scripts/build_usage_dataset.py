"""Build regular-season-rates-usage-v1: rates-v1 plus prior-season workload share in every history slot. Offline.

Each slot gains count_share and yards_share after its five rates-v1 fields: the slot's regular-season count and
yards over the slot school's regular-season team totals (data/processed/team_regular_totals/v1). A share is
present only for a roster-verified slot with an observed total, a complete team box set and a positive
denominator; otherwise it is masked, never imputed. Slot seasons precede the outcome season (rates-v1 check).
Folds, partitions, cohorts, targets and evaluation scales are copied unchanged from rates-v1.
"""

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

BASE = Path("data/processed/regular_season_rates/rates-v1")
TOTALS = Path("data/processed/team_regular_totals/v1")
OUT = Path("data/processed/regular_season_rates/usage-v1")
CONFIG = Path("config/regular_season_rates_usage.json")
BASE_FIELDS, FIELDS = 5, 7
DENOMINATORS = {"QB": ("pass_attempts", "net_passing_yards"), "RB": ("rushing_attempts", "rushing_yards"),
                "WR": ("completions", "net_passing_yards"), "TE": ("completions", "net_passing_yards")}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path):
    with open(path) as stream:
        return [json.loads(line) for line in stream]


def team_index(rows):
    index = {}
    for row in rows:
        key = (row["school"], row["season"])
        if key in index:
            raise ValueError(f"Duplicate team totals: {key}")
        index[key] = row
    return index


def slot_shares(slot, position, outcome_year, teams):
    """([count_share, yards_share], [masks], reason) for one rates-v1 source history slot."""
    if slot["year"] >= outcome_year:
        raise ValueError(f"History slot at or after the outcome season: {slot['year']} >= {outcome_year}")
    if slot["school"] is None or not slot["roster_verified"]:
        return [None, None], [False, False], "slot_unverified"
    team = teams.get((slot["school"], slot["year"]))
    if team is None:
        return [None, None], [False, False], "no_fbs_team_totals"
    if team["status"] != "complete":
        return [None, None], [False, False], "team_totals_incomplete"
    values, masks = [], []
    for value, observed, field in zip(slot["values"], slot["observed_mask"], DENOMINATORS[position]):
        ok = observed and team[field] > 0
        values.append(value / team[field] if ok else None)
        masks.append(ok)
    reason = ("present" if all(masks) else "total_unobserved" if not any(slot["observed_mask"])
              else "partial")
    return values, masks, reason


def widen(flat, source, teams):
    """rates-v1 flat row with shares inserted after each slot's five fields (slot-major, oldest first)."""
    if flat["example_id"] != source["example_id"] or len(flat["history"]) != 3 * BASE_FIELDS:
        raise ValueError(f"Flat/source mismatch: {flat['example_id']}")
    history, history_mask, reasons = [], [], []
    for s, slot in enumerate(source["history"]):
        if slot["season_offset"] != flat["season_offsets"][s]:
            raise ValueError(f"Slot order mismatch: {flat['example_id']}")
        values, masks, reason = slot_shares(slot, flat["position"], flat["outcome_year"], teams)
        history += flat["history"][s * BASE_FIELDS:(s + 1) * BASE_FIELDS] + values
        history_mask += flat["history_mask"][s * BASE_FIELDS:(s + 1) * BASE_FIELDS] + masks
        reasons.append(reason)
    return {**flat, "history": history, "history_mask": history_mask}, reasons


def coverage(rows, reasons):
    tally = Counter()
    for row, row_reasons in zip(rows, reasons):
        for offset, reason in zip(row["season_offsets"], row_reasons):
            tally[(row["cohort"], row["position"], offset, reason)] += 1
    out = {}
    for (cohort, position, offset, reason), n in sorted(tally.items()):
        out.setdefault(cohort, {}).setdefault(position, {}).setdefault(str(offset), {})[reason] = n
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    base_manifest = json.loads((BASE / "manifest.json").read_text())
    if base_manifest["dataset_version"] != "regular-season-rates-v1":
        raise ValueError("Base must be regular-season-rates-v1")
    for name in ("source.jsonl", "flat.jsonl"):
        if digest(BASE / name) != base_manifest["outputs"][name]["sha256"]:
            raise ValueError(f"rates-v1 {name} hash mismatch")
    totals_manifest = json.loads((TOTALS / "manifest.json").read_text())
    if digest(TOTALS / "totals.jsonl") != totals_manifest["totals_sha256"]:
        raise ValueError("Team totals hash mismatch")
    teams = team_index(read_jsonl(TOTALS / "totals.jsonl"))
    sources = {r["example_id"]: r for r in read_jsonl(BASE / "source.jsonl")}
    flats = read_jsonl(BASE / "flat.jsonl")
    if len(sources) != len(flats):
        raise ValueError("Source and flat row counts differ")
    widened = [widen(f, sources[f["example_id"]], teams) for f in flats]
    rows, reasons = [w[0] for w in widened], [w[1] for w in widened]
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "flat.jsonl", "w") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    manifest = {
        "dataset_version": "regular-season-rates-usage-v1", "built_at": datetime.now(timezone.utc).isoformat(),
        "config_sha256": digest(CONFIG), "script_sha256": digest(__file__),
        "inputs": {str(p): digest(p) for p in (BASE / "manifest.json", BASE / "source.jsonl", BASE / "flat.jsonl",
                                               TOTALS / "manifest.json", TOTALS / "totals.jsonl")},
        "prediction_cutoff": base_manifest["prediction_cutoff"],
        "config": base_manifest["config"],
        "schema": {**base_manifest["schema"],
                   "history_slot_fields": base_manifest["schema"]["history_slot_fields"] + ["count_share", "yards_share"],
                   "flat_history": "3 slots x 7 fields, slot-major, oldest first",
                   "share_denominators": DENOMINATORS,
                   "share_rule": "roster-verified slot, observed total, complete regular-season team box set, positive denominator; else masked"},
        "outputs": {"flat.jsonl": {"sha256": digest(OUT / "flat.jsonl"), "bytes": (OUT / "flat.jsonl").stat().st_size}},
        "share_coverage": coverage(rows, reasons),
        "folds": base_manifest["folds"]}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(json.dumps(Counter(r for rr in reasons for r in rr), indent=1))


if __name__ == "__main__":
    main()
