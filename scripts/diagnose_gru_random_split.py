"""Compare the selected Phase 3 GRUs on shuffled, athlete-grouped transfer splits."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from diagnose_mlp_random_split import athlete_overlap, partition_metadata, transfer_pool
from phase2_models import (POSITIONS, Preprocessor, digest, load_dataset, metrics, persistence,
                           predict_network, train_network)
from run_phase2 import provenance, write_json


def split_athletes(rows, fraction, seed, group_by="player_id"):
    """Hold out whole athletes, so no held-out outcome reappears in a training history."""
    folds = round(1 / fraction) if 0 < fraction < 1 else 0
    if folds < 2 or not math.isclose(folds * fraction, 1):
        raise ValueError("Split fraction must be 1/k for an integer k >= 2")
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    train_index, held_index = next(splitter.split(rows, [r["position"] for r in rows], [r[group_by] for r in rows]))
    training, held = [rows[i] for i in train_index], [rows[i] for i in held_index]
    if athlete_overlap(training, held)["shared_athletes"]:
        raise ValueError("Athlete-grouped split shares athletes")
    if {r["position"] for r in held} != set(POSITIONS):
        raise ValueError("Held-out split lacks a position")
    return training, held


def fit_preprocessing(player_rows, training, context):
    preprocessing = Preprocessor().fit(player_rows, training, 3, context)
    preprocessing.fit_player_partition = "frozen_2024_pretraining"
    preprocessing.fit_destination_partition = "random_transfer_training" if context else None
    return preprocessing


def summarize(fits, split_seeds):
    result = {}
    for treatment in sorted({f["treatment"] for f in fits}):
        selected = [f for f in fits if f["treatment"] == treatment]
        by_split = {str(seed): {
            split: float(np.mean([f["metrics"][split]["primary_score"] for f in selected if f["split_seed"] == seed]))
            for split in ("training", "development")} for seed in split_seeds}
        result[treatment] = {
            "by_split": by_split,
            "mean": {split: float(np.mean([v[split] for v in by_split.values()])) for split in ("training", "development")},
            "development_split_std_ddof0": float(np.std([v["development"] for v in by_split.values()])),
            "by_position": {p: {target: {measure: float(np.mean([
                f["metrics"]["development"]["by_position"][p][target][measure] for f in selected]))
                for measure in ("mae", "rmse")} for target in ("count", "yards")} for p in POSITIONS}}
        if treatment != "persistence":
            result[treatment]["mean_within_split_seed_std_ddof0"] = float(np.mean([np.std([
                f["metrics"]["development"]["primary_score"] for f in selected if f["split_seed"] == seed])
                for seed in split_seeds]))
    return result


def common_score(measured, scales):
    return sum(measured["by_position"][p]["yards"]["mae"] / scales[p] for p in POSITIONS) / 4


def temporal_reference(previous, treatments, scales):
    """Recompute the frozen Phase 3 selections on the shared 2024 scales; no refits."""
    result = {}
    for treatment in treatments:
        chosen = previous["selected"].get(treatment["name"])
        settings = {k: v for k, v in treatment.items() if k not in ("name", "destination_context")}
        if chosen is None or chosen["settings"] != settings:
            raise ValueError(f"Treatment must match the selected Phase 3 GRU: {treatment['name']}")
        fits = [f for f in previous["fits"] if f["variant"] == treatment["name"] and
                f["configuration_index"] == chosen["configuration_index"]]
        if not fits:
            raise ValueError(f"Missing temporal reference: {treatment['name']}")
        result[treatment["name"]] = {
            "original": chosen["selection_score"],
            "common_scales": {"training": float(np.mean([common_score(f["training_metrics"], scales) for f in fits])),
                              "development": float(np.mean([common_score(f["metrics"], scales) for f in fits]))}}
    return result


def run(args):
    config = json.loads(args.config.read_text())
    manifest, rows = load_dataset(args.dataset_dir)
    prior = json.loads(args.prior_run.read_text())
    previous = json.loads(args.reference_run.read_text())
    if previous["flat_sha256"] != manifest["outputs"]["flat.jsonl"]["sha256"] or previous["test_2025_evaluated"]:
        raise ValueError("Reference run must use the same dataset without 2025 evaluation")
    if (config["development_years"] != [2023, 2024] or config["reference_fold"] != 2024 or
            config["seeds"] != manifest["config"]["seeds"] or config["history_length"] != 3 or
            config["group_by"] != "player_id"):
        raise ValueError("Retain the established years, model seeds, normalization corpus, history, and grouping")
    if not config["split_seeds"] or len(set(config["split_seeds"])) != len(config["split_seeds"]):
        raise ValueError("Provide unique split seeds")
    budget = manifest["config"]["compute_budget"]
    if (not 1 <= config["pilot_epochs"] <= config["epochs"] <= budget["max_transfer_epochs"] or
            config["early_stopping_patience"] < 1):
        raise ValueError("Invalid epoch ceiling or patience")
    if not config["treatments"] or len({t["name"] for t in config["treatments"]}) != len(config["treatments"]):
        raise ValueError("Provide unique existing treatments")
    for treatment in config["treatments"]:
        if treatment["destination_context"] != treatment["name"].endswith("destination"):
            raise ValueError("Treatment name and destination context disagree")
    reference = temporal_reference(previous, config["treatments"], manifest["folds"]["2024"]["evaluation_yards_scales_ddof0"])
    consumed_hours = prior["cumulative_development_hours"]
    if not math.isfinite(consumed_hours) or consumed_hours < previous["cumulative_development_hours"]:
        raise ValueError("Prior run must account for at least the reference run's compute")
    remaining_hours = budget["development_device_hours"] - consumed_hours
    if remaining_hours <= 0:
        raise RuntimeError("No development compute budget remains")
    if args.output_dir.exists():
        raise FileExistsError(f"Use a new output directory: {args.output_dir}")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    deadline = started + remaining_hours * 3600
    pool = transfer_pool(rows, manifest, config["development_years"])
    reference_fold = manifest["folds"][str(config["reference_fold"])]
    player_rows = [rows[key] for key in reference_fold["partitions"]["pretraining"]]
    scales = reference_fold["evaluation_yards_scales_ddof0"]
    prepared = {}
    for seed in config["split_seeds"]:
        training, development = split_athletes(pool, config["development_fraction"], seed)
        inner_training, inner_validation = split_athletes(training, config["internal_validation_fraction"], seed + 10000)
        prepared[seed] = (training, development, inner_training, inner_validation)
    widest = max(config["treatments"], key=lambda t: t["hidden_size"])
    training = prepared[config["split_seeds"][0]][0]
    _, pilot = train_network(widest, fit_preprocessing(player_rows, training, widest["destination_context"]), training, 0,
                             config["pilot_epochs"], budget["batch_size"], budget["max_parameters_per_model"],
                             deadline=deadline, encoder="gru")
    ceiling = sum(math.ceil(len(values[i]) / budget["batch_size"]) for values in prepared.values() for i in (0, 2))
    ceiling *= len(config["treatments"]) * len(config["seeds"]) * config["epochs"]
    estimated_hours = 2 * pilot["seconds"] / pilot["optimizer_steps"] * ceiling / 3600
    if estimated_hours > remaining_hours:
        raise RuntimeError("Pilot estimate exceeds the remaining development budget")
    args.output_dir.mkdir(parents=True)
    checkpoints = args.output_dir / "checkpoints"
    checkpoints.mkdir()
    result = {**provenance(args, manifest, config), "diagnostic_script_sha256": digest(__file__),
              "helper_script_sha256": digest(Path(__file__).with_name("diagnose_mlp_random_split.py")),
              "prior_run_sha256": digest(args.prior_run), "prior_development_hours": consumed_hours,
              "temporal_reference_run_sha256": digest(args.reference_run), "pilot": pilot,
              "optimizer_step_ceiling": ceiling, "estimated_hours_with_2x_margin": estimated_hours,
              "evaluation_yards_scales_ddof0": scales,
              "protocol": "Position-stratified splits grouped by athlete, so no held-out athlete's rows or own outcomes "
                          "appear in training rows or histories. Seasons are mixed, and destination prior-season team "
                          "totals can aggregate held-out athletes' outcomes. Fixed same-school normalization from the "
                          "original 2024 fold; training-only destination moments; nested athlete-grouped duration "
                          "selection; fresh outer refits. Selected Phase 3 GRU settings; no new hyperparameter search.",
              "temporal_reference": reference, "partitions": {}, "fits": []}
    write_json(args.output_dir / "run.json", result)
    with (args.output_dir / "predictions.jsonl").open("w") as stream:
        for split_seed, (training, development, inner_training, inner_validation) in prepared.items():
            result["partitions"][str(split_seed)] = {
                **{name: partition_metadata(values) for name, values in (
                    ("training", training), ("development", development),
                    ("inner_training", inner_training), ("inner_validation", inner_validation))},
                "athlete_overlap": athlete_overlap(training, development),
                "inner_athlete_overlap": athlete_overlap(inner_training, inner_validation)}
            persistence_predictions, medians = persistence(training, development)
            result["fits"].append({"treatment": "persistence", "split_seed": split_seed,
                "missing_history_medians": medians, "metrics": {
                    "training": metrics(training, persistence(training, training)[0], scales),
                    "development": metrics(development, persistence_predictions, scales)}})
            for treatment in config["treatments"]:
                context = treatment["destination_context"]
                preprocessing = fit_preprocessing(player_rows, training, context)
                inner_preprocessing = fit_preprocessing(player_rows, inner_training, context)
                for seed in config["seeds"]:
                    _, inner_log = train_network(treatment, inner_preprocessing, inner_training, seed, config["epochs"],
                        budget["batch_size"], budget["max_parameters_per_model"], validation=inner_validation,
                        scales=scales, patience=config["early_stopping_patience"], deadline=deadline, encoder="gru")
                    duration = inner_log["best_epoch"]
                    model, log = train_network(treatment, preprocessing, training, seed, duration,
                        budget["batch_size"], budget["max_parameters_per_model"], deadline=deadline, encoder="gru")
                    predictions = predict_network(model, preprocessing, development)
                    measured = {"training": metrics(training, predict_network(model, preprocessing, training), scales),
                                "development": metrics(development, predictions, scales)}
                    checkpoint = checkpoints / f"{treatment['name']}_split{split_seed}_seed{seed}.pt"
                    torch.save({"state_dict": model.state_dict(), "encoder": "gru", "settings": treatment,
                                "preprocessing": preprocessing.metadata(), "duration": duration}, checkpoint)
                    result["fits"].append({"treatment": treatment["name"], "split_seed": split_seed,
                        "seed": seed, "epochs": duration, "settings": treatment, "metrics": measured,
                        "training_log": log, "inner_training": inner_log,
                        "preprocessing": preprocessing.metadata(), "inner_preprocessing": inner_preprocessing.metadata(),
                        "checkpoint": str(checkpoint), "checkpoint_sha256": digest(checkpoint)})
                    for row, prediction in zip(development, predictions):
                        stream.write(json.dumps({"treatment": treatment["name"], "split_seed": split_seed, "seed": seed,
                            "example_id": row["example_id"], "year": row["outcome_year"], "position": row["position"],
                            "prediction": prediction.tolist()}, allow_nan=False) + "\n")
                    print(f"{treatment['name']} split {split_seed} seed {seed}: epochs {duration}, "
                          f"train {measured['training']['primary_score']:.4f}, dev {measured['development']['primary_score']:.4f}", flush=True)
            write_json(args.output_dir / "run.json", result)
    result["summary"] = summarize(result["fits"], config["split_seeds"])
    result["elapsed_seconds"] = time.perf_counter() - started
    result["development_device_hours"] = result["elapsed_seconds"] / 3600
    result["cumulative_development_hours"] = consumed_hours + result["development_device_hours"]
    result["predictions_sha256"] = digest(args.output_dir / "predictions.jsonl")
    write_json(args.output_dir / "run.json", result)
    print(json.dumps({"summary": result["summary"], "temporal_reference": reference}, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/gru_random_split_80_20_diagnostic.json"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/processed/phase1"))
    parser.add_argument("--prior-run", type=Path, required=True, help="Latest run.json accounting for cumulative compute")
    parser.add_argument("--reference-run", type=Path, default=Path("outputs/phase3/development/run.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/phase3/random_split_80_20_diagnostic"))
    with threadpool_limits(limits=1):
        run(parser.parse_args())


if __name__ == "__main__":
    main()
