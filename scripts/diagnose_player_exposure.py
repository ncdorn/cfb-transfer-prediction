"""Compare games played and matching per-game history features on development GRUs."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from phase2_models import Network, digest, load_dataset, metrics, predict_network, train_network
from player_exposure import ExposurePreprocessor, load_exposure
from run_phase2 import prepare, save_predictions, score_errors, write_json
from run_phase4 import save_checkpoint
from run_phase5 import grouped_interval
from summarize_phase2 import summarize
from summarize_phase3 import prediction_groups


def prepare_exposure(rows, fold, year, exposure, variant, internal=False):
    training, heldout, pre, scales = prepare(rows, fold, year, 3, False, True, internal)
    if variant != "baseline":
        augmented = ExposurePreprocessor()
        augmented.__dict__.update(vars(pre))
        pre = augmented.fit_exposure(training, exposure, variant)
    return training, heldout, pre, scales


def run(args):
    if args.output_dir.exists():
        raise FileExistsError(f"Use a new run directory: {args.output_dir}")
    config = json.loads(args.config.read_text())
    manifest, rows = load_dataset(args.dataset_dir)
    exposure_manifest, exposure = load_exposure(args.exposure_dir, manifest, rows)
    budget = manifest["config"]["compute_budget"]
    if (config["development_years"] != [2023, 2024] or config["seeds"] != [0, 1, 2] or
            config["variants"] != ["baseline", "masked_exposure", "games", "games_and_totals", "games_and_rates"] or
            config["early_stopping_patience"] < 1 or config["bootstrap_repetitions"] < 1 or
            not 1 <= config["pilot_epochs"] <= budget["max_transfer_epochs"]):
        raise ValueError("Invalid frozen development years, seeds, ablations or compute settings")
    prior = json.loads(Path(config["prior_run"]).read_text())
    frozen = json.loads(Path(config["frozen_contract"]).read_text())
    reference = json.loads(Path(config["reference_run"]).read_text())
    flat_hash = manifest["outputs"]["flat.jsonl"]["sha256"]
    if any(source["test_2025_evaluated"] or source["flat_sha256"] != flat_hash for source in (prior, frozen, reference)):
        raise ValueError("Reference sources must preserve the frozen data and exclude 2025")
    if config["settings"] != frozen["models"]["gru_scratch_h3_player"]["settings"]:
        raise ValueError("Exposure experiment must hold the selected scratch GRU settings fixed")
    consumed = prior["cumulative_development_hours"]
    remaining = budget["development_device_hours"] - consumed
    if not math.isfinite(remaining) or remaining <= 0:
        raise RuntimeError("No development compute remains")
    started = time.perf_counter()
    deadline = started + remaining * 3600
    prepared = {(variant, year, internal): prepare_exposure(rows, manifest["folds"][str(year)], year, exposure, variant, internal)
                for variant in config["variants"] for year in (2023, 2024) for internal in (True, False)}
    pilot_started = time.perf_counter()
    train, val, pre, scales = prepared[("games_and_rates", 2023, True)]
    _, pilot = train_network(config["settings"], pre, train, 0, config["pilot_epochs"], budget["batch_size"],
                             budget["max_parameters_per_model"], val, scales,
                             config["early_stopping_patience"], deadline, encoder="gru")
    pilot_seconds = time.perf_counter() - pilot_started
    steps = sum(math.ceil(len(value[0]) / budget["batch_size"]) for value in prepared.values())
    steps *= budget["max_transfer_epochs"] * len(config["seeds"])
    estimate = steps * pilot["seconds"] / pilot["optimizer_steps"] * 2 / 3600
    cumulative_pilot = prior["cumulative_pilot_hours"] + pilot_seconds / 3600
    if estimate > (deadline - time.perf_counter()) / 3600 or cumulative_pilot > budget["pilot_device_hours"]:
        raise RuntimeError("Exposure pilot exceeds remaining compute allowance")
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "checkpoints").mkdir()
    scripts = {name: digest(Path(__file__).with_name(name)) for name in
               ("diagnose_player_exposure.py", "player_exposure.py", "phase2_models.py", "run_phase2.py")}
    result = {"config": config, "config_sha256": digest(args.config), "scripts": scripts,
              "flat_sha256": flat_hash, "dataset_manifest_sha256": digest(args.dataset_dir / "manifest.json"),
              "exposure_manifest_sha256": digest(args.exposure_dir / "manifest.json"), "exposure_manifest": exposure_manifest,
              "prior_run_sha256": digest(config["prior_run"]), "reference_run_sha256": digest(config["reference_run"]),
              "frozen_contract_sha256": digest(config["frozen_contract"]), "prior_development_hours": consumed,
              "pilot": {**pilot, "optimizer_step_ceiling": steps, "estimated_hours_with_2x_margin": estimate},
              "cumulative_pilot_hours": cumulative_pilot, "fits": [], "summary": {}, "test_2025_evaluated": False}
    write_json(args.output_dir / "run.json", result)
    reference_dir = Path(config["reference_run"]).parent
    reference_predictions = prediction_groups(reference_dir, reference)
    errors = {variant: {} for variant in config["variants"]}
    slices = {}
    with (args.output_dir / "predictions.jsonl").open("w") as stream:
        for variant in config["variants"]:
            scores = {}
            for year in (2023, 2024):
                train, val, inner_pre, inner_scales = prepared[(variant, year, True)]
                training, heldout, pre, scales = prepared[(variant, year, False)]
                year_errors, year_scores = [], []
                for seed in config["seeds"]:
                    _, inner_log = train_network(config["settings"], inner_pre, train, seed, budget["max_transfer_epochs"],
                        budget["batch_size"], budget["max_parameters_per_model"], val, inner_scales,
                        config["early_stopping_patience"], deadline, encoder="gru")
                    duration = inner_log["best_epoch"]
                    model, outer_log = train_network(config["settings"], pre, training, seed, duration,
                        budget["batch_size"], budget["max_parameters_per_model"], deadline=deadline, encoder="gru")
                    prediction = predict_network(model, pre, heldout)
                    if variant == "baseline":
                        records = reference_predictions[(config["reference_variant"], config["reference_configuration_index"], year, seed)]
                        if ([r["example_id"] for r in records] != [r["example_id"] for r in heldout] or
                                not np.array_equal(prediction, np.array([r["prediction"] for r in records]))):
                            raise ValueError("Retrained control does not reproduce the frozen scratch GRU exactly")
                    fit = {"variant": variant, "configuration_index": 0, "year": year, "seed": seed,
                           "settings": config["settings"], "duration": duration, "inner_training": inner_log,
                           "outer_training": outer_log, "preprocessing": pre.metadata(), "inner_preprocessing": inner_pre.metadata(),
                           "metrics": metrics(heldout, prediction, scales), "sequence_size": pre.features(heldout)["sequence"].shape[2]}
                    fit.update(save_checkpoint(args.output_dir / "checkpoints" / f"{variant}_{year}_s{seed}.pt",
                                              model, pre, config["settings"], "gru", duration))
                    result["fits"].append(fit)
                    save_predictions(stream, variant, 0, seed, year, heldout, prediction)
                    year_errors.append(score_errors(heldout, prediction, scales))
                    year_scores.append(fit["metrics"]["primary_score"])
                    # Predictor-defined exposure groups use previous-season games only.
                    groups = {"previous_full_season_1_to_6_games": np.array([0 < (exposure[r["example_id"]]["values"][-1][0] or 0) <= 6 for r in heldout]),
                              "previous_full_season_7_plus_games": np.array([(exposure[r["example_id"]]["values"][-1][0] or 0) >= 7 for r in heldout]),
                              "previous_games_unknown": np.array([exposure[r["example_id"]]["values"][-1][0] is None for r in heldout])}
                    slices.setdefault(variant, {}).setdefault(str(year), []).append({"seed": seed, "groups": {
                        name: summarize([r for r, keep in zip(heldout, mask) if keep], prediction[mask]) for name, mask in groups.items()}})
                errors[variant][year] = np.mean(year_errors, axis=0)
                scores[str(year)] = {"mean_score": float(np.mean(year_scores)), "seed_scores": year_scores,
                                     "seed_score_std_ddof0": float(np.std(year_scores))}
            result["summary"][variant] = {"by_year": scores, "selection_score": float(np.mean([v["mean_score"] for v in scores.values()]))}
            write_json(args.output_dir / "run.json", result)
            print(f"Exposure {variant}: {result['summary'][variant]['selection_score']:.6f}", flush=True)
    folds = {year: {"rows": prepared[("baseline", year, False)][1]} for year in (2023, 2024)}
    pairs = [("baseline", v) for v in config["variants"] if v != "baseline"]
    pairs += [("masked_exposure", "games_and_rates"), ("games", "games_and_rates"), ("games_and_totals", "games_and_rates")]
    result["comparisons"] = {f"{model}_minus_{reference}": {
        group: grouped_interval(folds, errors[reference], errors[model], config["bootstrap_repetitions"], group)
        for group in ("athlete", "destination")} for reference, model in pairs}
    result["exposure_slices"] = slices
    result["predictions_sha256"] = digest(args.output_dir / "predictions.jsonl")
    result["elapsed_seconds"] = time.perf_counter() - started
    result["development_device_hours"] = (result["elapsed_seconds"] - pilot_seconds) / 3600
    result["cumulative_development_hours"] = consumed + result["development_device_hours"]
    if result["cumulative_development_hours"] > budget["development_device_hours"]:
        raise RuntimeError("Development compute allowance exhausted")
    write_json(args.output_dir / "run.json", result)
    write_json(args.output_dir / "verification.json", verify(args.output_dir, args.dataset_dir, args.exposure_dir))
    lines = ["# Prior games played development experiment", "", config["protocol"], "",
             "| Model | 2023 | 2024 | Equal-year mean |", "| --- | ---: | ---: | ---: |"]
    for variant, summary in result["summary"].items():
        lines.append(f"| {variant} | {summary['by_year']['2023']['mean_score']:.6f} | {summary['by_year']['2024']['mean_score']:.6f} | {summary['selection_score']:.6f} |")
    (args.output_dir / "summary.md").write_text("\n".join(lines) + "\n")
    return result


def verify(directory, dataset_dir, exposure_dir):
    result = json.loads((directory / "run.json").read_text())
    manifest, rows = load_dataset(dataset_dir)
    _, exposure = load_exposure(exposure_dir, manifest, rows)
    if (result["test_2025_evaluated"] or result["dataset_manifest_sha256"] != digest(dataset_dir / "manifest.json") or
            result["exposure_manifest_sha256"] != digest(exposure_dir / "manifest.json")):
        raise ValueError("Exposure experiment dataset/hash/2025 guard mismatch")
    for name in ("prior_run", "reference_run", "frozen_contract"):
        if digest(result["config"][name]) != result[name + "_sha256"]:
            raise ValueError("Exposure reference or frozen contract hash mismatch")
    groups = prediction_groups(directory, result)
    expected = {(variant, 0, year, seed) for variant in result["config"]["variants"] for year in (2023, 2024) for seed in (0, 1, 2)}
    seen = set()
    for fit in result["fits"]:
        key = tuple(fit[k] for k in ("variant", "configuration_index", "year", "seed"))
        if key in seen or key not in expected:
            raise ValueError("Unexpected or duplicate exposure fit")
        seen.add(key)
        fold = manifest["folds"][str(fit["year"])]
        _, heldout, pre, scales = prepare_exposure(rows, fold, fit["year"], exposure, fit["variant"])
        _, _, inner_pre, _ = prepare_exposure(rows, fold, fit["year"], exposure, fit["variant"], True)
        if digest(fit["checkpoint"]) != fit["checkpoint_sha256"]:
            raise ValueError("Exposure checkpoint hash mismatch")
        saved = torch.load(fit["checkpoint"], weights_only=True)
        if (saved["preprocessing"] != pre.metadata() or fit["preprocessing"] != pre.metadata() or
                fit["inner_preprocessing"] != inner_pre.metadata() or saved["settings"] != fit["settings"] or
                saved["duration"] != fit["duration"] or fit["duration"] != fit["inner_training"]["best_epoch"]):
            raise ValueError("Exposure preprocessing/settings/duration mismatch")
        features = pre.features(heldout)
        model = Network(features["player"].shape[1], 0, fit["settings"]["hidden_size"], "gru", sequence_size=features["sequence"].shape[2])
        model.load_state_dict(saved["state_dict"])
        records = groups[key]
        prediction = np.array([record["prediction"] for record in records])
        if ([record["example_id"] for record in records] != fold["partitions"]["heldout"] or
                not np.array_equal(prediction, predict_network(model, pre, heldout)) or metrics(heldout, prediction, scales) != fit["metrics"]):
            raise ValueError("Exposure checkpoint does not reproduce predictions/metrics")
    if seen != expected or set(groups) != expected:
        raise ValueError("Incomplete exposure fits/predictions")
    return {"verified_transfer_checkpoints": len(seen), "run_sha256": digest(directory / "run.json"), "test_2025_evaluated": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "verify"))
    parser.add_argument("--config", type=Path, default=Path("config/player_exposure.json"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/processed/phase1"))
    parser.add_argument("--exposure-dir", type=Path, default=Path("data/processed/player_exposure"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/player_exposure/development"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        if args.mode == "run":
            run(args)
        else:
            print(json.dumps(verify(args.output_dir, args.dataset_dir, args.exposure_dir), indent=2))


if __name__ == "__main__":
    main()
