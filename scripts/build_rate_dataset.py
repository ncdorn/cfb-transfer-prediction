"""Build regular-season-rates-v1/v2: retrospective-v1 examples joined to verified regular-season GP. Offline.

Rates use CFBD regular-season totals divided by accepted official regular-season GP (R1 labels). History
slots gain verified GP and their matching rates. Unknown GP stays masked, GP=0 makes rates undefined, and
reserved final-test outcomes are never exposed. Folds are the frozen retrospective-v1 partitions.
"""

import argparse
import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

POSITIONS = ("QB", "RB", "WR", "TE")
RATE_TARGETS = ("count_per_game", "yards_per_game")
TRAINING_SCALE_PARTITIONS = {"transfer_train": "evaluation_rate_scales_ddof0",
                             "internal_transfer_train": "internal_evaluation_rate_scales_ddof0"}
CONFIG = Path("config/regular_season_rates_dataset.json")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path):
    with open(path) as stream:
        return [json.loads(line) for line in stream]


def write_jsonl(path, rows):
    with open(path, "w") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")


def check_gates(gates, waived):
    """Every participation gate passes unless the config explicitly waives it; a waiver must name a failing gate."""
    if not isinstance(waived, dict) or not all(isinstance(r, str) and r.strip() for r in waived.values()):
        raise ValueError("Gate waivers must map each gate name to a written reason")
    if set(waived) - set(gates) or any(gates[g] for g in waived):
        raise ValueError(f"Waivers {sorted(waived)} must name failing gates of {gates}")
    if not all(ok for g, ok in gates.items() if g not in waived):
        raise ValueError(f"Participation gates not met: {gates}")


def label_index(records, games_max):
    """(player_id, school, season) -> R1 record, validating every accepted label's horizon and counts."""
    index = {}
    for record in records:
        key = (record["player_id"], record["school"], record["season"])
        if key in index:
            raise ValueError(f"Duplicate participation record: {key}")
        index[key] = record
        accepted = record["label_status"] == "accepted"
        gp = record["games_played"]
        if not accepted:
            if gp is not None:
                raise ValueError(f"Unaccepted record carries GP: {key}")
            continue
        games = record["accepted_game_ids"]
        excluded = record["excluded_postseason_game_ids"] or []
        if type(gp) is not int or games is None:
            raise ValueError(f"Accepted GP must be an integer with a game set: {key}")
        if len(set(games)) != len(games) or set(games) & set(excluded):
            raise ValueError(f"Duplicate or postseason game in the accepted regular-season set: {key}")
        if not 0 <= gp <= len(games) <= games_max:
            raise ValueError(f"GP {gp} outside 0..{len(games)} accepted games (horizon max {games_max}): {key}")
    return index


def use_of(record, example_id, role):
    uses = [u for u in record["uses"] if u["example_id"] == example_id and u["role"] == role]
    if len(uses) > 1:
        raise ValueError(f"Duplicate {role} use for {example_id}")
    return uses[0] if uses else None


def games_label(record):
    """(GP or None, tier, status, numerator_disagreement) for one R1 record, or unknown when absent."""
    if record is None:
        return None, "unknown", "not_inventoried", False
    accepted = record["label_status"] == "accepted"
    return (record["games_played"] if accepted else None, record["verification_tier"], record["label_status"],
            accepted and bool(record["numerator_disagreement"]))


def rates(values, observed, gp):
    """Per-game values and masks. Undefined (masked) for unknown or zero GP; a verified zero total is a zero rate."""
    if gp is not None and gp == 0 and any(m and v for v, m in zip(values, observed)):
        raise ValueError("Zero GP with nonzero production")
    if gp is None or gp == 0:
        return [None, None], [False, False]
    return [v / gp if m else None for v, m in zip(values, observed)], list(observed)


def history_slot(example, slot, labels):
    if slot["year"] != example["outcome_year"] + slot["season_offset"] or slot["year"] >= example["outcome_year"]:
        raise ValueError(f"History slot violates the cutoff: {example['example_id']} {slot['year']}")
    record = None
    if slot["school"] is not None and slot["roster_verified"]:
        record = labels.get((example["player_id"], slot["school"], slot["year"]))
        if record is not None:
            use = use_of(record, example["example_id"], "history")
            if use is not None and (use["values"] != slot["values"] or use["observed_mask"] != slot["observed_mask"]):
                raise ValueError(f"History values disagree with the participation inventory: {example['example_id']}")
    gp, tier, status, _ = games_label(record)
    if slot["school"] is None or not slot["roster_verified"]:
        status = "slot_unverified"
    rate_values, rate_mask = rates(slot["values"], slot["observed_mask"], gp)
    return {"year": slot["year"], "season_offset": slot["season_offset"], "school": slot["school"],
            "values": slot["values"], "observed_mask": slot["observed_mask"], "games_played": gp,
            "games_mask": gp is not None, "games_tier": tier, "games_status": status,
            "rates": rate_values, "rate_mask": rate_mask, "roster_present": slot["roster_present"],
            "roster_verified": slot["roster_verified"], "padding": slot["padding"], "sources": slot["sources"]}


def outcome(example, labels, reserved_years):
    """Outcome totals, GP and rates. Reserved outcomes expose no label of any kind."""
    key = (example["player_id"], example["school"], example["outcome_year"])
    record = labels.get(key)
    if example["outcome_year"] in reserved_years:
        if record is not None and use_of(record, example["example_id"], "outcome") is not None:
            raise ValueError(f"Reserved outcome has a participation label: {example['example_id']}")
        return {"totals": [None, None], "totals_mask": [False, False], "totals_status": "reserved",
                "games_played": None, "games_mask": False, "games_tier": "unknown", "games_status": "reserved",
                "numerator_disagreement": False, "rates": [None, None], "rate_mask": [False, False],
                "rate_pair": False, "outcome_label_reserved": True, "games_source": None}
    if record is None or use_of(record, example["example_id"], "outcome") is None:
        raise ValueError(f"Outcome missing from the participation inventory: {example['example_id']}")
    if use_of(record, example["example_id"], "outcome")["values"] != example["targets"]:
        raise ValueError(f"Outcome totals disagree with the participation inventory: {example['example_id']}")
    gp, tier, status, flagged = games_label(record)
    rate_values, rate_mask = rates(example["targets"], example["target_mask"], gp)
    return {"totals": example["targets"], "totals_mask": example["target_mask"],
            "totals_status": example["label_status"], "games_played": gp, "games_mask": gp is not None,
            "games_tier": tier, "games_status": status, "numerator_disagreement": flagged, "rates": rate_values,
            "rate_mask": rate_mask, "rate_pair": all(rate_mask), "outcome_label_reserved": False,
            "games_source": record["official_source"]}


def build_example(example, labels, reserved_years):
    history = [history_slot(example, slot, labels) for slot in example["history"]]
    return {**{k: example[k] for k in ("example_id", "cohort", "player_id", "player_name", "school", "outcome_year",
                                         "position", "cutoff", "destination_year", "destination_values",
                                         "destination_sources", "label_sources", "cohort_sources")},
            "history": history, **outcome(example, labels, reserved_years)}


def slot_vector(slot):
    """Slot-major field order: count, yards, games_played, count_per_game, yards_per_game."""
    values = slot["values"] + [slot["games_played"]] + slot["rates"]
    masks = slot["observed_mask"] + [slot["games_mask"]] + slot["rate_mask"]
    return values, masks


def views(row, destination_mask):
    slots = [slot_vector(s) for s in row["history"]]
    common = {"example_id": row["example_id"], "cohort": row["cohort"], "player_id": row["player_id"],
              "outcome_year": row["outcome_year"], "position": row["position"],
              "season_offsets": [s["season_offset"] for s in row["history"]],
              "roster_present": [s["roster_present"] for s in row["history"]],
              "roster_verified": [s["roster_verified"] for s in row["history"]],
              "padding_mask": [s["padding"] for s in row["history"]],
              "destination": row["destination_values"], "destination_mask": destination_mask,
              "targets": row["rates"] + [row["games_played"]],
              "target_mask": row["rate_mask"] + [row["games_mask"]],
              "totals": row["totals"], "totals_mask": row["totals_mask"],
              "numerator_disagreement": row["numerator_disagreement"],
              "outcome_label_reserved": row["outcome_label_reserved"]}
    flat = {**common, "history": [v for values, _ in slots for v in values],
            "history_mask": [m for _, masks in slots for m in masks]}
    sequence = {**common, "history": [values for values, _ in slots], "history_mask": [masks for _, masks in slots]}
    return flat, sequence


def population_std(values):
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))


def rate_scales(rows, minimum, exclude_flagged=False):
    """Population (ddof=0) scales of complete rate pairs per position; fail below the frozen minimum."""
    scales = {}
    for position in POSITIONS:
        pairs = [r["rates"] for r in rows if r["position"] == position and r["rate_pair"]
                 and not (exclude_flagged and r["numerator_disagreement"])]
        if len(pairs) < minimum:
            raise ValueError(f"{position}: {len(pairs)} training rate pairs (< {minimum})")
        scales[position] = {t: population_std([p[i] for p in pairs]) for i, t in enumerate(RATE_TARGETS)}
        if not all(math.isfinite(v) and v > 0 for v in scales[position].values()):
            raise ValueError(f"{position}: nonpositive or nonfinite rate scale {scales[position]}")
    return scales


def cohort_ids(rows, exclude_flagged=False):
    """The sensitivity drops flagged rows from the rate-pair cohort only: the flag concerns the numerator, not GP."""
    return {"rate_pairs": [r["example_id"] for r in rows if r["rate_pair"]
                           and not (exclude_flagged and r["numerator_disagreement"])],
            "games_labels": [r["example_id"] for r in rows if r["games_mask"]]}


# Partition -> (cohort, years relative to the fold year Y). Validation partitions are a single season.
PARTITIONS = {"transfer_train": ("transfer", None, -1), "heldout": ("transfer", 0, 0),
              "internal_transfer_train": ("transfer", None, -2), "internal_transfer_validation": ("transfer", -1, -1),
              "pretraining": ("same_school", None, -1), "internal_pretraining": ("same_school", None, -2),
              "pretraining_duration_train": ("same_school", None, -2),
              "pretraining_duration_validation": ("same_school", -1, -1),
              "internal_pretraining_duration_train": ("same_school", None, -3),
              "internal_pretraining_duration_validation": ("same_school", -2, -2)}
DURATION_SPLITS = {"pretraining": ("pretraining_duration_train", "pretraining_duration_validation"),
                   "internal_pretraining": ("internal_pretraining_duration_train",
                                            "internal_pretraining_duration_validation")}


def check_partitions(fold, partitions, rows):
    """Exact cohort and temporal boundary for every partition; nested splits disjointly cover their corpus."""
    year = int(fold)
    if set(partitions) != set(PARTITIONS):
        raise ValueError(f"Fold {fold} has unexpected partitions: {sorted(partitions)}")
    for name, ids in partitions.items():
        if not ids or len(set(ids)) != len(ids) or not set(ids) <= rows.keys():
            raise ValueError(f"Fold {fold} {name} is empty or has duplicate/unknown examples")
        cohort, first, last = PARTITIONS[name]
        for i in ids:
            offset = rows[i]["outcome_year"] - year
            if rows[i]["cohort"] != cohort or offset > last or (first is not None and offset < first):
                raise ValueError(f"Fold {fold} {name} violates its cohort or temporal boundary: {i}")
        if len({rows[i]["outcome_label_reserved"] for i in ids}) != 1:
            raise ValueError(f"Fold {fold} {name} mixes reserved and labeled outcomes")
    for corpus, (train, validation) in DURATION_SPLITS.items():
        a, b = set(partitions[train]), set(partitions[validation])
        if a & b or a | b != set(partitions[corpus]):
            raise ValueError(f"Fold {fold} duration splits do not disjointly cover {corpus}")
    if set(partitions["internal_transfer_train"]) | set(partitions["internal_transfer_validation"]) != \
            set(partitions["transfer_train"]):
        raise ValueError(f"Fold {fold} internal transfer splits do not cover transfer training")


def check_purged(fold, purged, partitions, rows):
    heldout = {rows[i]["player_id"] for i in partitions["heldout"]}
    for name, ids in purged.items():
        if not set(ids) <= set(partitions[name]) or any(rows[i]["player_id"] in heldout for i in ids):
            raise ValueError(f"Fold {fold} purged {name} is not a held-out-athlete-free subset")


def folds(base_folds, rows, config):
    out = {}
    for fold, body in base_folds.items():
        partitions = body["partitions"]
        check_partitions(fold, partitions, rows)
        check_purged(fold, body["athlete_purged_partitions"], partitions, rows)
        entry = {"role": body["role"], "partitions": partitions,
                 "athlete_purged_partitions": body["athlete_purged_partitions"], "cohorts": {}}
        for variant, exclude in (("all_accepted", False), ("excluding_numerator_disagreement", True)):
            entry["cohorts"][variant] = {name: ("reserved" if rows[ids[0]]["outcome_label_reserved"]
                                                else cohort_ids([rows[i] for i in ids], exclude))
                                         for name, ids in partitions.items()}
            for name, key in TRAINING_SCALE_PARTITIONS.items():
                entry.setdefault(key, {})[variant] = rate_scales(
                    [rows[i] for i in partitions[name]], config["scale_min_training_rate_pairs"], exclude)
        out[fold] = entry
    return out


def coverage(rows):
    def tally(selected):
        return {"examples": len(selected), "games_labels": sum(r["games_mask"] for r in selected),
                "verified_zero_games": sum(r["games_played"] == 0 for r in selected),
                "rate_pairs": sum(r["rate_pair"] for r in selected),
                "numerator_disagreement_rate_pairs": sum(r["rate_pair"] and r["numerator_disagreement"]
                                                        for r in selected)}
    groups = defaultdict(list)
    for r in rows:
        groups[(r["cohort"], r["outcome_year"], r["position"])].append(r)
    history = Counter((r["cohort"], r["outcome_label_reserved"], s["season_offset"], s["games_status"] == "accepted")
                      for r in rows for s in r["history"])
    verified_zero_totals = [r for r in rows if r["cohort"] == "transfer" and r["totals_status"] != "observed_season"
                            and not r["outcome_label_reserved"]]
    return {
        "by_cohort_year_position": {"|".join(map(str, k)): tally(v) for k, v in sorted(groups.items())},
        "outcome_games_status": {c: dict(Counter(r["games_status"] for r in rows if r["cohort"] == c))
                                 for c in ("transfer", "same_school")},
        "outcome_games_tier": {c: dict(Counter(r["games_tier"] for r in rows if r["cohort"] == c and r["games_mask"]))
                               for c in ("transfer", "same_school")},
        "history_games_labels": {f"{c}|reserved={res}|offset={o}|accepted={a}": n
                                 for (c, res, o, a), n in sorted(history.items())},
        "label_qualified_cohort": {
            "note": ("retrospective-v1 admits only outcomes with verified regular-season totals, so athletes who "
                     "never appeared are largely absent; GP supervision is conditional on that cohort and is "
                     "not an unconditional availability or injury label."),
            "transfer_verified_zero_totals": len(verified_zero_totals),
            "transfer_verified_zero_totals_with_games": sum(r["games_mask"] for r in verified_zero_totals),
            "transfer_verified_zero_games": sum(r["games_played"] == 0 for r in rows if r["cohort"] == "transfer"),
            "same_school_verified_zero_games": sum(r["games_played"] == 0 for r in rows if r["cohort"] == "same_school")},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    started = time.perf_counter()
    config = json.loads(args.config.read_text())
    base_dir, label_dir, out_dir = (Path(config[k]) for k in ("base_dataset_dir", "participation_dir", "output_dir"))

    manifest = json.loads((base_dir / "manifest.json").read_text())
    if manifest["dataset_version"] != config["base_dataset_version"]:
        raise ValueError("Base dataset version mismatch")
    source_path = base_dir / "source.jsonl"
    if digest(source_path) != manifest["outputs"]["source.jsonl"]["sha256"]:
        raise ValueError("Base source table hash mismatch")
    report = json.loads((label_dir / "report.json").read_text())
    labels_path = label_dir / "labels.jsonl"
    if report["version"] != config["participation_version"] or digest(labels_path) != report["outputs"]["labels.jsonl"]:
        raise ValueError("Participation labels do not match their report")
    waived = config.get("waived_participation_gates", {})
    check_gates(report["gates"], waived)
    if waived and config.get("participation_accepted_label_sha256") != report["accepted_label_sha256"]:
        raise ValueError("Gate waivers apply only to the accepted-label build they pin")

    records = read_jsonl(labels_path)
    if "statcrew_validation_met" in waived and any(
            r["label_status"] == "accepted" and str(r["verification_tier"]).startswith("statcrew") for r in records):
        raise ValueError("StatCrew validation is waived, but StatCrew labels are accepted")
    labels = label_index(records, config["games_max"])
    reserved = set(config["reserved_outcome_years"])
    base_rows = read_jsonl(source_path)
    flat_masks = {r["example_id"]: r["destination_mask"] for r in read_jsonl(base_dir / "flat.jsonl")}
    rows = [build_example(example, labels, reserved) for example in base_rows]
    by_id = {r["example_id"]: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate example IDs")

    out_dir.mkdir(parents=True, exist_ok=True)
    flat, sequence = zip(*(views(r, flat_masks[r["example_id"]]) for r in rows))
    write_jsonl(out_dir / "source.jsonl", rows)
    write_jsonl(out_dir / "flat.jsonl", flat)
    write_jsonl(out_dir / "sequence.jsonl", sequence)
    script = Path(__file__)
    result = {
        "dataset_version": config["dataset_version"], "built_at": datetime.now(timezone.utc).isoformat(),
        "config": config, "config_sha256": digest(args.config),
        "script_hashes": {str(script): digest(script)},
        "inputs": {**{str(p): digest(p) for p in (base_dir / "manifest.json", source_path, base_dir / "flat.jsonl",
                                                  labels_path, label_dir / "report.json")},
                   # the acceptance rules the labels were built with, not the working-tree copy
                   "config/participation_acceptance.json": report["inputs"]["config/participation_acceptance.json"]},
        "participation_accepted_label_sha256": report["accepted_label_sha256"],
        "participation_gates": report["gates"], "waived_participation_gates": waived,
        "prediction_cutoff": "August 1 00:00 UTC of the outcome year (inherited from retrospective-v1)",
        "schema": {
            "history_slot_fields": config["history_slot_fields"], "history_order": [-3, -2, -1],
            "flat_history": "3 slots x 5 fields, slot-major, oldest first; sequence view is 3 x 5",
            "destination_fields": manifest["schema"]["destination_fields"],
            "targets": config["outcome_targets"], "totals": ["count", "yards"],
            "position_counts": manifest["schema"]["targets"],
            "games_max": config["games_max"], "games_max_rule": config["games_max_rule"],
            "missing_values": "null with false masks; unknown GP never zero; GP=0 masks both rates",
            "reserved": "outcome_label_reserved rows expose no totals, GP or rates"},
        "outputs": {name: {"sha256": digest(out_dir / name), "bytes": (out_dir / name).stat().st_size}
                    for name in ("source.jsonl", "flat.jsonl", "sequence.jsonl")},
        "coverage": coverage(rows),
        "folds": folds(manifest["folds"], by_id, config),
    }
    result["build_seconds"] = time.perf_counter() - started
    (out_dir / "manifest.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    summary = {f: {k: v for k, v in body["evaluation_rate_scales_ddof0"]["all_accepted"].items()}
               for f, body in result["folds"].items()}
    print(json.dumps({"outputs": result["outputs"], "label_qualified_cohort": result["coverage"]["label_qualified_cohort"],
                      "evaluation_rate_scales": summary}, indent=1))


if __name__ == "__main__":
    main()
