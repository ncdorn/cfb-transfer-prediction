"""Test MLP capacity on development folds with fixed or chronological training durations."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from phase2_models import Network, digest, load_dataset, metrics, predict_network, train_network
from run_phase2 import paired_interval, prepare, provenance, save_predictions, score_errors, write_json


def evaluate(model, preprocessing, training, development, scales):
    train_predictions = predict_network(model, preprocessing, training)
    dev_predictions = predict_network(model, preprocessing, development)
    return {"training": metrics(training, train_predictions, scales),
            "development": metrics(development, dev_predictions, scales)}, dev_predictions


def run(args):
    config = json.loads(args.config.read_text())
    manifest, rows = load_dataset(args.dataset_dir)
    previous = json.loads((args.baseline_dir / "run.json").read_text())
    budget = manifest["config"]["compute_budget"]
    variant = "mlp_h1_destination"
    duration_selection = config.get("duration_selection", "fixed_epochs")
    if duration_selection not in ("fixed_epochs", "chronological_internal"):
        raise ValueError("Unknown duration-selection protocol")
    if duration_selection == "chronological_internal" and config["early_stopping_patience"] < 1:
        raise ValueError("Early-stopping patience must be positive")
    consumed_hours = previous["development_device_hours"]
    prior_cap = budget["max_configurations_per_architecture"]
    prior_run = getattr(args, "prior_run", None)
    if prior_run is not None:
        prior = json.loads(prior_run.read_text())
        if (prior["baseline_run_sha256"] != digest(args.baseline_dir / "run.json") or
                prior["flat_sha256"] != previous["flat_sha256"] or prior["budget_revision"]["scope"] != variant):
            raise ValueError("Prior experiment must belong to this baseline and dataset")
        consumed_hours = prior["cumulative_development_hours"]
        prior_cap = prior["budget_revision"]["revised_cap"]
    if previous["flat_sha256"] != manifest["outputs"]["flat.jsonl"]["sha256"]:
        raise ValueError("Baseline and diagnostic must use identical data")
    if (config["development_years"] != [2023, 2024] or config["seeds"] != manifest["config"]["seeds"] or
            config["history_length"] != 1 or config["destination_context"] is not True):
        raise ValueError("Diagnostic must retain the baseline folds, seeds, and inputs")
    if not 1 <= config["epochs"] <= budget["max_transfer_epochs"] or not 1 <= config["pilot_epochs"] <= config["epochs"]:
        raise ValueError("Diagnostic epochs must remain inside the frozen ceiling")
    if (not 1 <= len(config["treatments"]) <= budget["max_configurations_per_architecture"] or
            len({t["name"] for t in config["treatments"]}) != len(config["treatments"]) or
            prior_cap + len(config["treatments"]) > config["revised_configuration_cap_for_target_variant"]):
        raise ValueError("Invalid diagnostic configuration revision")
    if args.output_dir.exists():
        raise FileExistsError(f"Use a new output directory: {args.output_dir}")
    args.output_dir.mkdir(parents=True)
    checkpoints = args.output_dir / "checkpoints"
    checkpoints.mkdir()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    remaining_hours = budget["development_device_hours"] - consumed_hours
    if remaining_hours <= 0:
        raise RuntimeError("No development compute budget remains")
    deadline = started + remaining_hours * 3600
    selected = previous["selected"][variant]["configuration_index"]
    prepared = {year: prepare(rows, manifest["folds"][str(year)], year, 1, True, True)
                for year in config["development_years"]}
    internal = ({year: prepare(rows, manifest["folds"][str(year)], year, 1, True, True, internal=True)
                 for year in config["development_years"]} if duration_selection == "chronological_internal" else {})
    training, development, preprocessing, scales = prepared[2023]
    largest = max(config["treatments"], key=lambda t: (t["hidden_size"], t.get("player_hidden_layers", 2),
                                                       t.get("fusion_hidden_layers", 1)))
    _, pilot = train_network(largest, preprocessing, training, 0, config["pilot_epochs"],
                             budget["batch_size"], budget["max_parameters_per_model"], deadline=deadline)
    seconds_per_step = pilot["seconds"] / pilot["optimizer_steps"] * 2
    step_ceiling = sum(math.ceil(len(values[0]) / budget["batch_size"]) for values in prepared.values())
    step_ceiling += sum(math.ceil(len(values[0]) / budget["batch_size"]) for values in internal.values())
    step_ceiling *= len(config["seeds"]) * len(config["treatments"]) * config["epochs"]
    if seconds_per_step * step_ceiling / 3600 > remaining_hours:
        raise RuntimeError("Diagnostic throughput estimate exceeds remaining development budget")
    result = {**provenance(args, manifest, config), "baseline_run_sha256": digest(args.baseline_dir / "run.json"),
              "diagnostic_script_sha256": digest(__file__), "pilot": pilot, "optimizer_step_ceiling": step_ceiling,
              "estimated_hours_with_2x_margin": seconds_per_step * step_ceiling / 3600,
              "duration_selection": duration_selection,
              "protocol": "Predeclared treatments; no outer-year epoch selection or automatic model promotion.",
              "prior_run_sha256": digest(prior_run) if prior_run is not None else None,
              "budget_revision": {"scope": variant, "original_configuration_cap": budget["max_configurations_per_architecture"],
                                  "prior_cap": prior_cap,
                                  "revised_cap": config["revised_configuration_cap_for_target_variant"],
                                  "unchanged_limits": "Parameter, epoch, data, seed, and device-hour ceilings."},
              "fits": [], "summary": {}}
    write_json(args.output_dir / "run.json", result)
    errors = {name: {} for name in ("baseline", *(t["name"] for t in config["treatments"]))}
    folds = {year: {"rows": values[1]} for year, values in prepared.items()}
    with (args.output_dir / "predictions.jsonl").open("w") as stream:
        for year, (training, development, preprocessing, scales) in prepared.items():
            for seed in config["seeds"]:
                original = next(f for f in previous["fits"] if f["variant"] == variant and
                                f["configuration_index"] == selected and f["year"] == year and f["seed"] == seed)
                if digest(original["checkpoint"]) != original["checkpoint_sha256"]:
                    raise ValueError("Baseline checkpoint hash mismatch")
                saved = torch.load(original["checkpoint"], weights_only=True)
                if preprocessing.metadata() != saved["preprocessing"]:
                    raise ValueError("Diagnostic preprocessing differs from the frozen baseline")
                features = preprocessing.features(training)
                baseline = Network(features["player"].shape[1], features["destination"].shape[1], saved["settings"]["hidden_size"])
                baseline.load_state_dict(saved["state_dict"])
                measured, predictions = evaluate(baseline, preprocessing, training, development, scales)
                if not math.isclose(measured["development"]["primary_score"], original["metrics"]["primary_score"], abs_tol=1e-7):
                    raise ValueError("Reloaded baseline does not reproduce its development score")
                result["fits"].append({"treatment": "baseline", "year": year, "seed": seed,
                                       "epochs": original["duration"], "metrics": measured})
                errors["baseline"].setdefault(year, []).append(score_errors(development, predictions, scales))
                save_predictions(stream, "baseline", 0, seed, year, development, predictions)
                for index, treatment in enumerate(config["treatments"]):
                    name = treatment["name"]
                    duration = config["epochs"]
                    inner_log = None
                    inner_preprocessing = None
                    if duration_selection == "chronological_internal":
                        inner_training, inner_validation, inner_preprocessing, inner_scales = internal[year]
                        _, inner_log = train_network(treatment, inner_preprocessing, inner_training, seed, config["epochs"],
                            budget["batch_size"], budget["max_parameters_per_model"], validation=inner_validation,
                            scales=inner_scales, patience=config["early_stopping_patience"], deadline=deadline)
                        duration = inner_log["best_epoch"]
                    model, log = train_network(treatment, preprocessing, training, seed, duration,
                                               budget["batch_size"], budget["max_parameters_per_model"], deadline=deadline)
                    measured, predictions = evaluate(model, preprocessing, training, development, scales)
                    checkpoint = checkpoints / f"{name}_{year}_s{seed}.pt"
                    torch.save({"state_dict": model.state_dict(), "settings": treatment,
                                "preprocessing": preprocessing.metadata(), "duration": duration}, checkpoint)
                    result["fits"].append({"treatment": name, "year": year, "seed": seed,
                                           "settings": treatment, "epochs": duration, "metrics": measured, "training_log": log,
                                           "inner_training": inner_log,
                                           "inner_preprocessing": inner_preprocessing.metadata() if inner_preprocessing is not None else None,
                                           "checkpoint": str(checkpoint), "checkpoint_sha256": digest(checkpoint)})
                    errors[name].setdefault(year, []).append(score_errors(development, predictions, scales))
                    save_predictions(stream, name, index, seed, year, development, predictions)
                    print(f"{name} {year} seed {seed}: train {measured['training']['primary_score']:.4f}, dev {measured['development']['primary_score']:.4f}", flush=True)
                write_json(args.output_dir / "run.json", result)
    for name in errors:
        fits = [f for f in result["fits"] if f["treatment"] == name]
        by_year = {str(year): {split: float(np.mean([f["metrics"][split]["primary_score"] for f in fits if f["year"] == year]))
                              for split in ("training", "development")} for year in config["development_years"]}
        result["summary"][name] = {"by_year": by_year,
                                   "equal_year_average": {split: float(np.mean([v[split] for v in by_year.values()]))
                                                          for split in ("training", "development")}}
        if name != "baseline":
            result["summary"][name]["paired_vs_baseline"] = paired_interval(
                folds, {y: np.mean(v, axis=0) for y, v in errors["baseline"].items()},
                {y: np.mean(v, axis=0) for y, v in errors[name].items()}, config["bootstrap_repetitions"])
    result["elapsed_seconds"] = time.perf_counter() - started
    result["cumulative_development_hours"] = consumed_hours + result["elapsed_seconds"] / 3600
    result["predictions_sha256"] = digest(args.output_dir / "predictions.jsonl")
    write_json(args.output_dir / "run.json", result)
    print(json.dumps(result["summary"], indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/mlp_bias_diagnostic.json"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/processed/phase1"))
    parser.add_argument("--baseline-dir", type=Path, default=Path("outputs/phase2/development"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/phase2/bias_diagnostic"))
    parser.add_argument("--prior-run", type=Path, help="Previous diagnostic run.json for cumulative compute/configuration accounting")
    with threadpool_limits(limits=1):
        run(parser.parse_args())


if __name__ == "__main__":
    main()
