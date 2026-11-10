"""Compare the existing width-32 MLPs on shuffled transfer season-pair splits."""

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from phase2_models import (POSITIONS, Preprocessor, digest, load_dataset, persistence,
                           predict_network, metrics, train_network)
from run_phase2 import provenance, write_json


def transfer_pool(rows, manifest, years):
    """Deduplicate rolling-fold membership; same-school pairs are not scratch training."""
    ids = set()
    for year in years:
        fold = manifest["folds"][str(year)]
        ids.update(fold["partitions"]["transfer_train"])
        ids.update(fold["partitions"]["heldout"])
    selected = [rows[key] for key in sorted(ids)]
    if not selected or any(r["cohort"] != "transfer" or r["outcome_year"] >= 2025 for r in selected):
        raise ValueError("Pool must contain only pre-2025 transfer pairs")
    return selected


def split_pairs(rows, fraction, seed):
    if not 0 < fraction < 1:
        raise ValueError("Split fraction must be between zero and one")
    training, validation = train_test_split(rows, test_size=fraction, random_state=seed,
                                          stratify=[r["position"] for r in rows])
    return training, validation


def partition_metadata(rows):
    return {"rows": len(rows), "example_ids": [r["example_id"] for r in rows],
            "by_year": dict(sorted(Counter(r["outcome_year"] for r in rows).items())),
            "by_position": dict(Counter(r["position"] for r in rows))}


def athlete_overlap(training, validation):
    training_players = {r["player_id"] for r in training}
    validation_players = {r["player_id"] for r in validation}
    return {"shared_athletes": len(training_players & validation_players),
            "validation_rows_with_training_athlete": sum(r["player_id"] in training_players for r in validation)}


def fit_preprocessing(player_rows, training):
    preprocessing = Preprocessor().fit(player_rows, training, 1, True)
    preprocessing.fit_player_partition = "frozen_2024_pretraining"
    preprocessing.fit_destination_partition = "random_transfer_training"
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
    return result


def temporal_reference(previous, treatments, scales):
    result = {}
    for treatment in treatments:
        fits = [f for f in previous["fits"] if f["treatment"] == treatment["name"]]
        if not fits:
            raise ValueError(f"Missing temporal reference: {treatment['name']}")
        # These are frozen scores, not new forecasts or refits. Use common scales for comparison.
        result[treatment["name"]] = {
            "original": previous["summary"][treatment["name"]]["equal_year_average"],
            "common_scales": {split: float(np.mean([
                sum(f["metrics"][split]["by_position"][p]["yards"]["mae"] / scales[p] for p in POSITIONS) / 4
                for f in fits])) for split in ("training", "development")}}
    return result


def run(args):
    config = json.loads(args.config.read_text())
    manifest, rows = load_dataset(args.dataset_dir)
    prior = json.loads(args.prior_run.read_text())
    reference_run = getattr(args, "reference_run", None) or args.prior_run
    previous = json.loads(reference_run.read_text())
    if any(run["flat_sha256"] != manifest["outputs"]["flat.jsonl"]["sha256"] for run in (prior, previous)):
        raise ValueError("Prior and reference experiments must use the same dataset")
    if (config["development_years"] != [2023, 2024] or config["reference_fold"] != 2024 or
            config["seeds"] != manifest["config"]["seeds"] or
            config["history_length"] != 1 or config["destination_context"] is not True):
        raise ValueError("Retain the established years, model seeds, normalization corpus, and inputs")
    if not config["split_seeds"] or len(set(config["split_seeds"])) != len(config["split_seeds"]):
        raise ValueError("Provide unique split seeds")
    budget = manifest["config"]["compute_budget"]
    if (not 1 <= config["pilot_epochs"] <= config["epochs"] <= budget["max_transfer_epochs"] or
            config["early_stopping_patience"] < 1):
        raise ValueError("Invalid epoch ceiling or patience")
    if not config["treatments"] or len({t["name"] for t in config["treatments"]}) != len(config["treatments"]):
        raise ValueError("Provide unique existing treatments")
    for treatment in config["treatments"]:
        expected = (next(t for t in previous["config"]["treatments"] if t["name"] == treatment["name"])
                    if treatment["name"] != "baseline" else
                    {"name": "baseline", "hidden_size": 32, "learning_rate": 0.001, "weight_decay": 0.01})
        if treatment != expected:
            raise ValueError("Reuse existing model settings without a new search")
    consumed_hours = prior["cumulative_development_hours"]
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
        training, development = split_pairs(pool, config["development_fraction"], seed)
        inner_training, inner_validation = split_pairs(training, config["internal_validation_fraction"], seed + 10000)
        prepared[seed] = (training, development, inner_training, inner_validation)
    training, development, inner_training, inner_validation = prepared[config["split_seeds"][0]]
    _, pilot = train_network(config["treatments"][0], fit_preprocessing(player_rows, training), training, 0,
                             config["pilot_epochs"], budget["batch_size"], budget["max_parameters_per_model"], deadline=deadline)
    ceiling = sum(math.ceil(len(values[i]) / budget["batch_size"]) for values in prepared.values() for i in (0, 2))
    ceiling *= len(config["treatments"]) * len(config["seeds"]) * config["epochs"]
    estimated_hours = 2 * pilot["seconds"] / pilot["optimizer_steps"] * ceiling / 3600
    if estimated_hours > remaining_hours:
        raise RuntimeError("Pilot estimate exceeds the remaining development budget")
    args.output_dir.mkdir(parents=True)
    checkpoints = args.output_dir / "checkpoints"
    checkpoints.mkdir()
    result = {**provenance(args, manifest, config), "diagnostic_script_sha256": digest(__file__),
              "prior_run_sha256": digest(args.prior_run), "pilot": pilot,
              "temporal_reference_run_sha256": digest(reference_run),
              "budget_revision": prior["budget_revision"],
              "optimizer_step_ceiling": ceiling, "estimated_hours_with_2x_margin": estimated_hours,
              "evaluation_yards_scales_ddof0": scales,
              "protocol": "Position-stratified pair splits; fixed same-school normalization from the original 2024 fold; "
                          "training-only destination moments; nested random duration selection; fresh outer refits. "
                          "Athletes and seasons are intentionally not grouped. No new hyperparameter search.",
              "temporal_reference": temporal_reference(previous, config["treatments"], scales),
              "partitions": {}, "fits": []}
    write_json(args.output_dir / "run.json", result)
    with (args.output_dir / "predictions.jsonl").open("w") as stream:
        for split_seed, (training, development, inner_training, inner_validation) in prepared.items():
            preprocessing = fit_preprocessing(player_rows, training)
            inner_preprocessing = fit_preprocessing(player_rows, inner_training)
            result["partitions"][str(split_seed)] = {
                **{name: partition_metadata(values) for name, values in (
                    ("training", training), ("development", development),
                    ("inner_training", inner_training), ("inner_validation", inner_validation))},
                "athlete_overlap": athlete_overlap(training, development)}
            persistence_predictions, medians = persistence(training, development)
            result["fits"].append({"treatment": "persistence", "split_seed": split_seed,
                "missing_history_medians": medians, "metrics": {
                    "training": metrics(training, persistence(training, training)[0], scales),
                    "development": metrics(development, persistence_predictions, scales)}})
            for treatment in config["treatments"]:
                for seed in config["seeds"]:
                    _, inner_log = train_network(treatment, inner_preprocessing, inner_training, seed, config["epochs"],
                        budget["batch_size"], budget["max_parameters_per_model"], validation=inner_validation,
                        scales=scales, patience=config["early_stopping_patience"], deadline=deadline)
                    duration = inner_log["best_epoch"]
                    model, log = train_network(treatment, preprocessing, training, seed, duration,
                        budget["batch_size"], budget["max_parameters_per_model"], deadline=deadline)
                    predictions = predict_network(model, preprocessing, development)
                    measured = {"training": metrics(training, predict_network(model, preprocessing, training), scales),
                                "development": metrics(development, predictions, scales)}
                    checkpoint = checkpoints / f"{treatment['name']}_split{split_seed}_seed{seed}.pt"
                    torch.save({"state_dict": model.state_dict(), "settings": treatment,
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
    result["cumulative_development_hours"] = consumed_hours + result["elapsed_seconds"] / 3600
    result["predictions_sha256"] = digest(args.output_dir / "predictions.jsonl")
    write_json(args.output_dir / "run.json", result)
    print(json.dumps(result["summary"], indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/mlp_random_split_diagnostic.json"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/processed/phase1"))
    parser.add_argument("--prior-run", type=Path, default=Path("outputs/phase2/regularization_width32/run.json"))
    parser.add_argument("--reference-run", type=Path, help="Temporal model report; defaults to --prior-run")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/phase2/random_split_diagnostic"))
    with threadpool_limits(limits=1):
        run(parser.parse_args())


if __name__ == "__main__":
    main()
