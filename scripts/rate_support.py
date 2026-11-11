"""R2 support check: verified regular-season rate pairs by fold, partition and position.

Offline. Joins the frozen retrospective-v1 folds to the R1 participation labels and applies the rate
plan's hard rules: every position present in every training and evaluation partition, at least two
training rate pairs, and positive finite population (ddof=0) evaluation scales. It reads labels only,
never model predictions or errors.
"""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

POSITIONS = ("QB", "RB", "WR", "TE")
TARGETS = ("count_per_game", "yards_per_game")
# Partition -> the transfer-training partition whose scales evaluate it (rate plan R2).
EVALUATED = {"heldout": "transfer_train", "internal_transfer_validation": "internal_transfer_train"}
TRAINING = ("transfer_train", "internal_transfer_train", "pretraining", "internal_pretraining",
            "pretraining_duration_train", "internal_pretraining_duration_train")
VALIDATION = ("pretraining_duration_validation", "internal_pretraining_duration_validation")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def population_std(values):
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))


def outcome_labels(labels_path):
    """example_id -> {gp, flagged, accepted} for every outcome use in the R1 label table."""
    out = {}
    with open(labels_path) as stream:
        for line in stream:
            record = json.loads(line)
            for use in record["uses"]:
                if use["role"] != "outcome":
                    continue
                if use["example_id"] in out:
                    raise ValueError(f"Duplicate outcome label: {use['example_id']}")
                accepted = record["label_status"] == "accepted"
                out[use["example_id"]] = {"gp": record["games_played"] if accepted else None,
                                          "flagged": accepted and bool(record["numerator_disagreement"])}
    return out


def partition_support(ids, examples, labels, exclude_flagged=False):
    """Per-position counts and rate-pair standard deviations for one partition."""
    rows = {p: {"examples": 0, "gp_labels": 0, "verified_zero_gp": 0, "rate_pairs": 0, "flagged": 0,
                "rates": []} for p in POSITIONS}
    for example_id in ids:
        example = examples[example_id]
        row = rows[example["position"]]
        row["examples"] += 1
        label = labels.get(example_id)
        if label is None or label["gp"] is None or (exclude_flagged and label["flagged"]):
            continue
        row["gp_labels"] += 1
        if label["gp"] == 0:
            row["verified_zero_gp"] += 1
            continue
        if not all(example["target_mask"]):
            continue  # unknown production: no rate pair
        row["rate_pairs"] += 1
        row["flagged"] += label["flagged"]
        row["rates"].append([v / label["gp"] for v in example["targets"]])
    for row in rows.values():
        rates = row.pop("rates")
        row["std_ddof0"] = ({t: population_std([r[i] for r in rates]) for i, t in enumerate(TARGETS)}
                            if rates else None)
    return rows


def check_fold(fold, partitions, examples, labels, exclude_flagged=False):
    support = {name: partition_support(ids, examples, labels, exclude_flagged)
               for name, ids in partitions.items() if name in TRAINING + VALIDATION + tuple(EVALUATED)}
    failures = []
    for name, rows in support.items():
        for position in POSITIONS:
            row = rows[position]
            if name in TRAINING and row["rate_pairs"] < 2:
                failures.append(f"{fold} {name} {position}: {row['rate_pairs']} training rate pairs (<2)")
            if name not in TRAINING and row["rate_pairs"] < 1:
                failures.append(f"{fold} {name} {position}: no evaluation rate pairs")
    for evaluated, scale_partition in EVALUATED.items():
        if evaluated not in support:
            continue
        for position in POSITIONS:
            std = support[scale_partition][position]["std_ddof0"] or {}
            for target in TARGETS:
                value = std.get(target)
                if value is None or not math.isfinite(value) or value <= 0:
                    failures.append(f"{fold} {scale_partition} {position} {target}: scale {value}")
    return support, failures


def minimums(support_by_fold):
    """Smallest rate-pair count per partition role across folds and positions."""
    least = {}
    for fold, support in support_by_fold.items():
        for name, rows in support.items():
            for position, row in rows.items():
                key = name
                if key not in least or row["rate_pairs"] < least[key]["rate_pairs"]:
                    least[key] = {"rate_pairs": row["rate_pairs"], "fold": fold, "position": position,
                                  "examples": row["examples"]}
    return least


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/processed/phase1"))
    parser.add_argument("--labels", type=Path,
                        default=Path("data/processed/regular_season_participation/labels-v1/labels.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("outputs/regular_season_rates/support_v1.json"))
    parser.add_argument("--folds", nargs="+", default=["2023", "2024", "2025"])
    args = parser.parse_args()

    manifest = json.loads((args.dataset_dir / "manifest.json").read_text())
    if manifest["dataset_version"] != "retrospective-v1":
        raise ValueError("Support check requires the archived retrospective-v1 folds")
    source = args.dataset_dir / "source.jsonl"
    if digest(source) != manifest["outputs"]["source.jsonl"]["sha256"]:
        raise ValueError("Frozen source table hash mismatch")
    with open(source) as stream:
        examples = {(r := json.loads(line))["example_id"]: r for line in stream}
    labels = outcome_labels(args.labels)

    result = {"dataset_version": manifest["dataset_version"],
              "inputs": {str(source): digest(source), str(args.labels): digest(args.labels)},
              "rules": {"training_min_rate_pairs": 2, "evaluation_min_rate_pairs": 1,
                        "scales": "population std (ddof=0) of transfer-training rate pairs, positive and finite",
                        "reserved_test": "2025 heldout is unlabeled until R5 and is not checked"},
              "variants": {}}
    failed = False
    for variant, exclude in (("all_accepted", False), ("excluding_numerator_disagreement", True)):
        by_fold, failures = {}, []
        for fold in args.folds:
            partitions = dict(manifest["folds"][fold]["partitions"])
            if fold == "2025":
                partitions.pop("heldout")  # reserved test outcomes: no participation labels before R5
            by_fold[fold], fold_failures = check_fold(fold, partitions, examples, labels, exclude)
            failures += fold_failures
        result["variants"][variant] = {"support": by_fold, "minimums": minimums(by_fold),
                                       "failures": failures, "passed": not failures}
        failed |= bool(failures)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for variant, body in result["variants"].items():
        print(variant, "PASS" if body["passed"] else "FAIL", *body["failures"], sep="\n  ")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
