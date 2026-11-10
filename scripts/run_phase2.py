"""Run the frozen Phase 2 development baselines; never evaluate the 2025 test set."""

import argparse
import json
import math
import pickle
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import sklearn
import torch
from threadpoolctl import threadpool_limits

from phase2_models import (POSITIONS, Preprocessor, digest, fit_tabular, load_dataset, metrics,
                           partition, persistence, predict_network, predict_tabular, targets,
                           train_network)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def setup(args):
    config = json.loads(args.config.read_text())
    manifest, rows = load_dataset(args.dataset_dir)
    budget = manifest["config"]["compute_budget"]
    if config["development_years"] != [2023, 2024] or config["seeds"] != manifest["config"]["seeds"]:
        raise ValueError("Development years and seeds must follow the frozen contract")
    if config["device"] != "cpu" or config["cpu_threads"] != 1:
        raise ValueError("This benchmark explicitly uses single-threaded CPU training")
    if config["history_lengths"] != [1, 3] or config["destination_context"] != [False, True]:
        raise ValueError("The baseline comparison requires both histories and context ablations")
    for family in ("ridge", "boosted_tree", "mlp"):
        if not 1 <= len(config[family]) <= budget["max_configurations_per_architecture"]:
            raise ValueError(f"Configuration cap violated: {family}")
    if args.output_dir.exists():
        raise FileExistsError(f"Use a new output directory to preserve previous runs: {args.output_dir}")
    args.output_dir.mkdir(parents=True)
    torch.set_num_threads(config["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    return config, manifest, rows, budget


def provenance(args, manifest, config):
    return {"created_at": datetime.now(timezone.utc).isoformat(), "dataset_version": manifest["dataset_version"],
            "dataset_manifest_sha256": digest(args.dataset_dir / "manifest.json"),
            "flat_sha256": manifest["outputs"]["flat.jsonl"]["sha256"], "config": config,
            "config_sha256": digest(args.config),
            "scripts": {str(p): digest(p) for p in (Path(__file__), Path(__file__).with_name("phase2_models.py"))},
            "versions": {"python": platform.python_version(), "numpy": np.__version__,
                         "scikit_learn": sklearn.__version__, "torch": torch.__version__},
            "hardware": {"platform": platform.platform(), "device": "cpu", "threads": torch.get_num_threads(),
                         "mps_available": torch.backends.mps.is_available(), "cuda_available": torch.cuda.is_available()},
            "test_2025_evaluated": False}


def prepare(rows, fold, year, history, context, neural, internal=False):
    prefix = "internal_" if internal else ""
    boundary = year - 1 if internal else year
    training = partition(rows, fold, prefix + "transfer_train", boundary)
    validation_name = "internal_transfer_validation" if internal else "heldout"
    validation = partition(rows, fold, validation_name, boundary + 1)
    if any(r["outcome_year"] != boundary for r in validation):
        raise ValueError("Validation season does not match the temporal boundary")
    if {r["example_id"] for r in training} & {r["example_id"] for r in validation}:
        raise ValueError("Overlapping training and validation examples")
    if neural:
        player_rows = partition(rows, fold, prefix + "pretraining", boundary)
    else:
        player_rows = training
    preprocessing = Preprocessor().fit(player_rows, training, history, context)
    preprocessing.fit_player_partition = prefix + "pretraining" if neural else prefix + "transfer_train"
    preprocessing.fit_destination_partition = prefix + "transfer_train" if context else None
    scales = fold[prefix + "evaluation_yards_scales_ddof0"]
    return training, validation, preprocessing, scales


def run_pilot(args):
    config, manifest, rows, budget = setup(args)
    started = time.perf_counter()
    deadline = started + budget["pilot_device_hours"] * 3600
    fold = manifest["folds"]["2023"]
    training = partition(rows, fold, "pretraining", 2023)
    transfers = partition(rows, fold, "transfer_train", 2023)
    player_preprocessing = Preprocessor().fit(training, transfers, 3, False)
    transfer_preprocessing = Preprocessor().fit(training, transfers, 3, True)
    settings = max(config["mlp"], key=lambda c: c["hidden_size"])
    measurements = {}
    for encoder in ("mlp", "gru"):
        for stage, preprocessing, pilot_rows in (("pretraining", player_preprocessing, training),
                                                  ("transfer", transfer_preprocessing, transfers)):
            _, log = train_network(settings, preprocessing, pilot_rows, 0, config["pilot_epochs"],
                                   budget["batch_size"], budget["max_parameters_per_model"], deadline=deadline,
                                   encoder=encoder)
            measurements[f"{encoder}_{stage}"] = log
            print(f"Pilot {encoder}/{stage}: {log['parameters']} parameters, {log['seconds']:.2f}s", flush=True)
    slowest = max(log["seconds"] / log["optimizer_steps"] for log in measurements.values())
    # Include both small-batch overhead and evaluation; this is a planning estimate, not a guarantee.
    seconds_per_step = slowest * 2
    neural_steps = 0
    for year in config["development_years"]:
        counts = manifest["folds"][str(year)]["counts"]
        neural_steps += sum(math.ceil(counts[k]["rows"] / budget["batch_size"])
                            for k in ("internal_transfer_train", "transfer_train"))
    neural_steps *= (len(config["history_lengths"]) * len(config["destination_context"]) *
                     len(config["mlp"]) * len(config["seeds"]) * budget["max_transfer_epochs"])
    report = {**provenance(args, manifest, config), "measurements": measurements,
              "phase2_neural_optimizer_step_ceiling": neural_steps,
              "seconds_per_step_with_2x_margin": seconds_per_step,
              "estimated_phase2_neural_hours": neural_steps * seconds_per_step / 3600,
              "estimated_required_matrix_development_hours": manifest["compute_estimate"][
                  "required_matrix_development_optimizer_step_ceiling"] * seconds_per_step / 3600,
              "estimated_required_matrix_final_hours": manifest["compute_estimate"][
                  "required_matrix_final_optimizer_step_ceiling"] * seconds_per_step / 3600,
              "elapsed_seconds": time.perf_counter() - started,
              "settings": settings,
              "note": "Largest configured hidden size; CPU-only throughput on 2022-or-earlier outcomes; 2x planning margin; no GRU forecast evaluation."}
    write_json(args.output_dir / "pilot.json", report)


def tree_duration(models, preprocessing, validation, scales):
    x = np.concatenate((preprocessing.features(validation)["player"],
                        preprocessing.features(validation)["destination"]), axis=1)
    curve = []
    for iteration, values in enumerate(zip(*(m.staged_predict(x) for m in models)), 1):
        predictions = preprocessing.inverse(np.column_stack(values), validation)
        curve.append({"iteration": iteration, "validation_score": metrics(validation, predictions, scales)["primary_score"]})
    best = min(range(len(curve)), key=lambda i: curve[i]["validation_score"])
    return best + 1, curve


def score_errors(rows, predictions, scales):
    values, mask = targets(rows)
    if not mask[:, 1].all():
        raise ValueError("The frozen supervised benchmark requires complete yards labels")
    return np.abs(predictions[:, 1] - values[:, 1]) / np.array([scales[r["position"]] for r in rows])


def paired_interval(folds, reference, model, repetitions):
    """Resample athletes across both folds and retain equal fold/position weighting."""
    athlete_ids = sorted({r["player_id"] for fold in folds.values() for r in fold["rows"]})
    indexed = {key: i for i, key in enumerate(athlete_ids)}
    differences = []
    for year, fold in folds.items():
        error = model[year] - reference[year]
        differences.append((np.array([indexed[r["player_id"]] for r in fold["rows"]]),
                            np.array([POSITIONS.index(r["position"]) for r in fold["rows"]]), error))

    def score(weights):
        components = []
        for athletes, positions, error in differences:
            for position in range(4):
                selected = positions == position
                counts = weights[athletes[selected]]
                if counts.sum() == 0:
                    raise ValueError("Bootstrap sample has no labels for a required position")
                components.append(float(np.average(error[selected], weights=counts)))
        return float(np.mean(components))

    rng = np.random.default_rng(0)
    samples = [score(np.bincount(rng.integers(len(athlete_ids), size=len(athlete_ids)), minlength=len(athlete_ids)))
               for _ in range(repetitions)]
    return {"difference": score(np.ones(len(athlete_ids))),
            "athlete_bootstrap_95_percentile_interval": np.quantile(samples, [0.025, 0.975]).tolist(),
            "repetitions": repetitions,
            "interpretation": "Development-set paired difference conditional on selected configurations; excludes model-selection uncertainty."}


def variant_name(family, history, context):
    return f"{family}_h{history}_{'destination' if context else 'player'}"


def run_development(args):
    config, manifest, rows, budget = setup(args)
    pilot = json.loads(args.pilot.read_text())
    if pilot["config_sha256"] != digest(args.config) or pilot["flat_sha256"] != manifest["outputs"]["flat.jsonl"]["sha256"]:
        raise ValueError("Pilot must use this configuration and dataset")
    if pilot["scripts"] != provenance(args, manifest, config)["scripts"]:
        raise ValueError("Rerun the pilot after changing the training implementation")
    if pilot["estimated_phase2_neural_hours"] > budget["development_device_hours"]:
        raise ValueError("Pilot estimate exceeds the development budget; revise the search before training")
    started = time.perf_counter()
    deadline = started + budget["development_device_hours"] * 3600
    result = {**provenance(args, manifest, config), "pilot_sha256": digest(args.pilot), "fits": [], "selected": {}}
    write_json(args.output_dir / "run.json", result)
    checkpoints = args.output_dir / "checkpoints"
    checkpoints.mkdir()
    predictions_file = (args.output_dir / "predictions.jsonl").open("w")
    folds, errors = {}, {}
    for year in config["development_years"]:
        fold = manifest["folds"][str(year)]
        training = partition(rows, fold, "transfer_train", year)
        heldout = partition(rows, fold, "heldout", year + 1)
        scales = fold["evaluation_yards_scales_ddof0"]
        predictions, medians = persistence(training, heldout)
        folds[year] = {"rows": heldout, "scales": scales}
        errors.setdefault("persistence", {})[year] = score_errors(heldout, predictions, scales)
        result["fits"].append({"variant": "persistence", "year": year, "metrics": metrics(heldout, predictions, scales),
                               "missing_history_training_position_medians": medians})
        save_predictions(predictions_file, "persistence", 0, 0, year, heldout, predictions)
    for family in ("ridge", "boosted_tree", "mlp"):
        for history in config["history_lengths"]:
            for context in config["destination_context"]:
                variant = variant_name(family, history, context)
                candidate_results = []
                for index, settings in enumerate(config[family]):
                    candidate_errors = {}
                    logs = []
                    for year in config["development_years"]:
                        fold = manifest["folds"][str(year)]
                        inner_train, inner_val, inner_pre, inner_scales = prepare(rows, fold, year, history, context, family == "mlp", True)
                        training, heldout, preprocessing, scales = prepare(rows, fold, year, history, context, family == "mlp")
                        seed_errors = []
                        # Ridge is deterministic; neural and boosted-tree configurations use all frozen seeds.
                        for seed in ([0] if family == "ridge" else config["seeds"]):
                            if time.perf_counter() >= deadline:
                                raise RuntimeError("Compute budget exhausted")
                            fit_started = time.perf_counter()
                            inner_log = None
                            if family == "mlp":
                                _, inner_log = train_network(settings, inner_pre, inner_train, seed,
                                    budget["max_transfer_epochs"], budget["batch_size"], budget["max_parameters_per_model"],
                                    inner_val, inner_scales, config["early_stopping_patience"], deadline)
                                duration = inner_log["best_epoch"]
                                model, train_log = train_network(settings, preprocessing, training, seed, duration,
                                    budget["batch_size"], budget["max_parameters_per_model"], deadline=deadline)
                                predictions = predict_network(model, preprocessing, heldout)
                                filename = f"{variant}_c{index}_{year}_s{seed}.pt"
                                torch.save({"state_dict": model.state_dict(), "settings": settings,
                                            "preprocessing": preprocessing.metadata(), "duration": duration}, checkpoints / filename)
                            else:
                                duration = 1
                                if family == "boosted_tree":
                                    inner_models = fit_tabular(family, settings, inner_pre, inner_train, seed, config["tree_max_iterations"])
                                    duration, curve = tree_duration(inner_models, inner_pre, inner_val, inner_scales)
                                    inner_log = {"best_iteration": duration, "curve": curve}
                                model = fit_tabular(family, settings, preprocessing, training, seed, duration)
                                predictions = predict_tabular(model, preprocessing, heldout)
                                train_log = {"iterations": duration}
                                filename = f"{variant}_c{index}_{year}_s{seed}.pkl"
                                with (checkpoints / filename).open("wb") as stream:
                                    pickle.dump({"models": model, "preprocessing": preprocessing, "settings": settings}, stream)
                            log = {"variant": variant, "configuration_index": index, "settings": settings, "year": year,
                                   "seed": seed, "duration": duration, "metrics": metrics(heldout, predictions, scales),
                                   "inner_training": inner_log, "outer_training": train_log,
                                   "preprocessing": preprocessing.metadata(), "inner_preprocessing": inner_pre.metadata(),
                                   "checkpoint": str(checkpoints / filename), "checkpoint_sha256": digest(checkpoints / filename),
                                   "seconds": time.perf_counter() - fit_started}
                            result["fits"].append(log)
                            logs.append(log)
                            seed_errors.append(score_errors(heldout, predictions, scales))
                            save_predictions(predictions_file, variant, index, seed, year, heldout, predictions)
                        candidate_errors[year] = np.mean(seed_errors, axis=0)
                        print(f"{variant} c{index} {year}: score {np.mean([l['metrics']['primary_score'] for l in logs if l['year'] == year]):.4f}", flush=True)
                    by_year = {str(year): {"mean_score": float(np.mean([l["metrics"]["primary_score"] for l in logs if l["year"] == year])),
                                          "seed_score_std_ddof0": float(np.std([l["metrics"]["primary_score"] for l in logs if l["year"] == year]))}
                               for year in config["development_years"]}
                    selection_score = float(np.mean([v["mean_score"] for v in by_year.values()]))
                    candidate_results.append({"configuration_index": index, "settings": settings,
                                              "selection_score": selection_score, "by_year": by_year})
                    errors[(variant, index)] = candidate_errors
                    write_json(args.output_dir / "run.json", result)
                selected = min(candidate_results, key=lambda r: r["selection_score"])
                result["selected"][variant] = {**selected, "candidates": candidate_results}
                errors[variant] = errors[(variant, selected["configuration_index"])]
    predictions_file.close()
    comparisons = {}
    for family in ("ridge", "boosted_tree", "mlp"):
        for history in config["history_lengths"]:
            reference, model = variant_name(family, history, False), variant_name(family, history, True)
            comparisons[f"{model}_minus_{reference}"] = paired_interval(folds, errors[reference], errors[model], config["bootstrap_repetitions"])
        for context in config["destination_context"]:
            reference, model = variant_name(family, 1, context), variant_name(family, 3, context)
            comparisons[f"{model}_minus_{reference}"] = paired_interval(folds, errors[reference], errors[model], config["bootstrap_repetitions"])
        model = variant_name(family, 3, True)
        comparisons[f"{model}_minus_persistence"] = paired_interval(folds, errors["persistence"], errors[model], config["bootstrap_repetitions"])
    result["comparisons"] = comparisons
    result["elapsed_seconds"] = time.perf_counter() - started
    result["development_device_hours"] = result["elapsed_seconds"] / 3600
    result["predictions_sha256"] = digest(args.output_dir / "predictions.jsonl")
    write_json(args.output_dir / "run.json", result)
    write_summary(args.output_dir / "summary.md", result)


def save_predictions(stream, variant, index, seed, year, rows, predictions):
    for row, pair in zip(rows, predictions):
        stream.write(json.dumps({"variant": variant, "configuration_index": index, "seed": seed, "year": year,
                                 "example_id": row["example_id"], "player_id": row["player_id"],
                                 "position": row["position"], "prediction": pair.tolist()}, allow_nan=False) + "\n")
    stream.flush()


def write_summary(path, result):
    persistence_scores = {r["year"]: r["metrics"]["primary_score"] for r in result["fits"] if r["variant"] == "persistence"}
    lines = ["# Phase 2 development results", "", "Lower position-balanced normalized yards MAE is better. 2025 was not evaluated.", "",
             "| Model | 2023 | 2024 | Equal-year mean |", "| --- | ---: | ---: | ---: |",
             f"| persistence | {persistence_scores[2023]:.4f} | {persistence_scores[2024]:.4f} | {np.mean(list(persistence_scores.values())):.4f} |"]
    for variant, selected in result["selected"].items():
        lines.append(f"| {variant} | {selected['by_year']['2023']['mean_score']:.4f} | {selected['by_year']['2024']['mean_score']:.4f} | {selected['selection_score']:.4f} |")
    lines += ["", "Scores average seeds, not ensemble predictions. Configuration selection uses both development years.", "",
              "| Paired comparison | Difference | Athlete bootstrap 95% interval |", "| --- | ---: | --- |"]
    for name, comparison in result["comparisons"].items():
        low, high = comparison["athlete_bootstrap_95_percentile_interval"]
        lines.append(f"| {name} | {comparison['difference']:.4f} | [{low:.4f}, {high:.4f}] |")
    lines += ["", "Intervals are conditional on model selection and exclude its uncertainty. Negative differences favor the first model.", "",
              f"Elapsed CPU device-hours: {result['development_device_hours']:.4f}.", "",
              "Full per-position/target errors, seed scores, preprocessing, curves, durations, and checkpoint hashes are in run.json."]
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pilot", "development"))
    parser.add_argument("--config", type=Path, default=Path("config/phase2.json"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/processed/phase1"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, default=Path("outputs/phase2/pilot/pilot.json"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        (run_pilot if args.mode == "pilot" else run_development)(args)


if __name__ == "__main__":
    main()
