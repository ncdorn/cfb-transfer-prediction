"""Summarize selected development predictions by position and observed history depth."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from phase2_models import POSITIONS, digest, load_dataset, targets


def summarize(rows, predictions):
    values, masks = targets(rows)
    result = {"rows": len(rows), "by_position": {}}
    for position in POSITIONS:
        selected = np.array([r["position"] == position for r in rows])
        if not selected.any():
            continue
        errors = {}
        for index, name in enumerate(("count", "yards")):
            eligible = selected & masks[:, index]
            if not eligible.any():
                continue
            residual = predictions[eligible, index] - values[eligible, index]
            errors[name] = {"labels": int(eligible.sum()), "mae": float(np.abs(residual).mean()),
                            "rmse": float(np.sqrt((residual ** 2).mean()))}
        result["by_position"][position] = errors
    return result


def diagnostics(run_dir, dataset_dir):
    run = json.loads((run_dir / "run.json").read_text())
    manifest, indexed = load_dataset(dataset_dir)
    if (digest(run_dir / "predictions.jsonl") != run["predictions_sha256"] or
            manifest["outputs"]["flat.jsonl"]["sha256"] != run["flat_sha256"]):
        raise ValueError("Prediction or dataset hash mismatch")
    groups = defaultdict(list)
    with (run_dir / "predictions.jsonl").open() as stream:
        for line in stream:
            record = json.loads(line)
            variant = record["variant"]
            if variant != "persistence" and record["configuration_index"] != run["selected"][variant]["configuration_index"]:
                continue
            groups[(variant, record["year"], record["seed"])].append(record)
    summaries = defaultdict(lambda: defaultdict(list))
    for (variant, year, seed), records in groups.items():
        rows = [indexed[r["example_id"]] for r in records]
        expected = manifest["folds"][str(year)]["partitions"]["heldout"]
        if [r["example_id"] for r in rows] != expected:
            raise ValueError("Predictions do not preserve the frozen evaluation rows/order")
        predictions = np.array([r["prediction"] for r in records])
        history_length = 1 if "_h1_" in variant else 3
        depths = [sum(any(r["history_mask"][j:j + 2]) for j in range(6 - 2 * history_length, 6, 2)) for r in rows]
        slices = {}
        for name, eligible in (("zero", np.array(depths) == 0), ("one", np.array(depths) == 1),
                               ("two_or_more", np.array(depths) >= 2)):
            slices[name] = summarize([r for r, keep in zip(rows, eligible) if keep], predictions[eligible])
        summaries[variant][str(year)].append({"seed": seed, "overall": summarize(rows, predictions),
                                              "history_slices": slices})
    report = {"run_sha256": digest(run_dir / "run.json"), "script_sha256": digest(__file__),
              "history_depth": "Number of calendar slots with any observed count/yard field in this model's input window.",
              "empty_slices": "Zero rows and no position metrics; no score is manufactured for absent groups.",
              "variants": dict(summaries)}
    (run_dir / "diagnostics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("outputs/phase2/development"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/processed/phase1"))
    args = parser.parse_args()
    diagnostics(args.run_dir, args.dataset_dir)


if __name__ == "__main__":
    main()
