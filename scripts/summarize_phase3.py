"""Verify scratch GRU artifacts and compare every capacity-matched MLP/GRU setting."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from phase2_models import Preprocessor, digest, load_dataset, metrics, predict_network
from run_phase2 import paired_interval, score_errors, variant_name, write_json
from run_phase3 import restore_checkpoint


def prediction_groups(directory, run):
    path = directory / "predictions.jsonl"
    if digest(path) != run["predictions_sha256"]:
        raise ValueError("Predictions hash mismatch")
    groups = {}
    with path.open() as stream:
        for line in stream:
            record = json.loads(line)
            key = tuple(record[name] for name in ("variant", "configuration_index", "year", "seed"))
            groups.setdefault(key, []).append(record)
    return groups


def summarize(run_dir, baseline_dir, dataset_dir):
    run = json.loads((run_dir / "run.json").read_text())
    baseline_path = baseline_dir / "run.json"
    baseline = json.loads(baseline_path.read_text())
    manifest, indexed = load_dataset(dataset_dir)
    if (digest(baseline_path) != run["baseline_run_sha256"] or
            any(r["flat_sha256"] != manifest["outputs"]["flat.jsonl"]["sha256"] or
                r["test_2025_evaluated"] for r in (run, baseline))):
        raise ValueError("Runs must share the frozen dataset and preserved baseline without 2025 evaluation")
    if len(run["config"]["gru"]) != len(baseline["config"]["mlp"]):
        raise ValueError("Capacity comparison requires paired configuration grids")
    groups = {"gru": prediction_groups(run_dir, run), "mlp": prediction_groups(baseline_dir, baseline)}
    folds = {year: {"rows": [indexed[key] for key in manifest["folds"][str(year)]["partitions"]["heldout"]]}
             for year in run["config"]["development_years"]}
    errors, verified = {}, 0
    for family, source in (("gru", run), ("mlp", baseline)):
        for fit in source["fits"]:
            if not fit["variant"].startswith(family + "_h3_"):
                continue
            key = tuple(fit[name] for name in ("variant", "configuration_index", "year", "seed"))
            records = groups[family][key]
            year = fit["year"]
            heldout = folds[year]["rows"]
            if [r["example_id"] for r in records] != [r["example_id"] for r in heldout]:
                raise ValueError("Predictions do not match frozen evaluation rows/order")
            predictions = np.array([r["prediction"] for r in records])
            scales = manifest["folds"][str(year)]["evaluation_yards_scales_ddof0"]
            if metrics(heldout, predictions, scales) != fit["metrics"]:
                raise ValueError("Saved predictions do not reproduce metrics")
            if family == "gru":
                model = restore_checkpoint(fit)
                saved = torch.load(fit["checkpoint"], weights_only=True)
                if (saved["preprocessing"] != fit["preprocessing"] or saved["settings"] != fit["settings"] or
                        saved["duration"] != fit["duration"] or fit["duration"] != fit["inner_training"]["best_epoch"]):
                    raise ValueError("Checkpoint metadata differs from the training report")
                preprocessing = Preprocessor()
                for name, value in saved["preprocessing"].items():
                    setattr(preprocessing, name, np.array(value) if value is not None and
                            name.endswith(("_mean", "_scale")) else value)
                if not np.array_equal(predict_network(model, preprocessing, heldout), predictions):
                    raise ValueError("Reloaded checkpoint does not reproduce predictions exactly")
                verified += 1
            errors[key] = score_errors(heldout, predictions, scales)
    comparisons = []
    for context in run["config"]["destination_context"]:
        mlp_variant, gru_variant = (variant_name(family, 3, context) for family in ("mlp", "gru"))
        for index, (mlp, gru) in enumerate(zip(baseline["config"]["mlp"], run["config"]["gru"])):
            if any(mlp[name] != gru[name] for name in ("learning_rate", "weight_decay")):
                raise ValueError("Matched configurations must share optimizer settings")
            parameters, scores = {}, {}
            for family, source, variant in (("mlp", baseline, mlp_variant), ("gru", run, gru_variant)):
                fits = [f for f in source["fits"] if f["variant"] == variant and f["configuration_index"] == index]
                counts = {f["outer_training"]["parameters"] for f in fits}
                if len(counts) != 1:
                    raise ValueError("Configuration must have one consistent parameter count")
                parameters[family] = counts.pop()
                scores[family] = {year: np.mean([errors[(variant, index, year, seed)] for seed in run["config"]["seeds"]], axis=0)
                                  for year in folds}
            if abs(parameters["gru"] / parameters["mlp"] - 1) >= 0.15:
                raise ValueError("Matched parameter counts must be within 15 percent")
            comparison = paired_interval(folds, scores["mlp"], scores["gru"], run["config"]["bootstrap_repetitions"])
            comparison["interpretation"] = "Fixed paired configurations on development folds; no multiple-comparison adjustment."
            comparisons.append({"context": context, "configuration_index": index,
                                "mlp_settings": mlp, "gru_settings": gru, "parameters": parameters,
                                "gru_minus_mlp": comparison})
    report = {"run_sha256": digest(run_dir / "run.json"), "baseline_run_sha256": digest(baseline_path),
              "script_sha256": digest(__file__), "verified_gru_checkpoints": verified,
              "test_2025_evaluated": False, "comparisons": comparisons}
    write_json(run_dir / "capacity_comparisons.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("outputs/phase3/development"))
    parser.add_argument("--baseline-dir", type=Path, default=Path("outputs/phase2/development"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/processed/phase1"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = summarize(args.run_dir, args.baseline_dir, args.dataset_dir)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
