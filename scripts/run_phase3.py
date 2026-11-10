"""Train scratch GRUs on development folds, with matched MLP and order comparisons."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from phase2_models import (Network, digest, load_dataset, metrics, predict_network,
                           tensor_features, train_network)
from run_phase2 import (paired_interval, prepare, provenance, save_predictions,
                        score_errors, variant_name, write_json)
from summarize_phase2 import diagnostics


def history_depth(row):
    return sum(any(row["history_mask"][i:i + 2]) for i in range(0, 6, 2))


def predict_reversed(model, preprocessing, rows):
    """Reverse complete scaled tokens, retaining each token's masks and calendar offset."""
    features = tensor_features(preprocessing, rows)
    features["sequence"] = features["sequence"].flip(1)
    model.eval()
    with torch.no_grad():
        predictions = model(features).numpy()
    return preprocessing.inverse(predictions, rows)


def restore_checkpoint(fit):
    path = Path(fit["checkpoint"])
    if digest(path) != fit["checkpoint_sha256"]:
        raise ValueError("Checkpoint hash mismatch")
    saved = torch.load(path, weights_only=True)
    model = Network(saved["preprocessing"]["history_length"] * 7 + 4,
                    12 if saved["preprocessing"]["context"] else 0,
                    saved["settings"]["hidden_size"], encoder=saved["encoder"])
    model.load_state_dict(saved["state_dict"])
    return model


def setup(args):
    config = json.loads(args.config.read_text())
    manifest, rows = load_dataset(args.dataset_dir)
    budget = manifest["config"]["compute_budget"]
    if (config["development_years"] != [2023, 2024] or config["seeds"] != manifest["config"]["seeds"] or
            config["history_length"] != 3 or config["destination_context"] != [False, True]):
        raise ValueError("Phase 3 must retain the frozen years, seeds, history, and context ablation")
    if config["device"] != "cpu" or config["cpu_threads"] != 1:
        raise ValueError("Phase 3 requires single-threaded CPU training")
    if (not 1 <= len(config["gru"]) <= budget["max_configurations_per_architecture"] or
            not 1 <= config["pilot_epochs"] <= budget["max_transfer_epochs"] or
            config["early_stopping_patience"] < 1 or config["bootstrap_repetitions"] < 1):
        raise ValueError("Invalid search, epoch, or diagnostic budget")
    if config["order_diagnostic"] != "reverse_calendar_tokens":
        raise ValueError("Unknown order diagnostic")
    baseline = json.loads((args.baseline_dir / "run.json").read_text())
    prior = json.loads(args.prior_run.read_text())
    flat_hash = manifest["outputs"]["flat.jsonl"]["sha256"]
    if any(run["flat_sha256"] != flat_hash or run["test_2025_evaluated"] for run in (baseline, prior)):
        raise ValueError("Baseline/prior run must use the same dataset without 2025 evaluation")
    baseline_hours = baseline["development_device_hours"]
    consumed = prior.get("cumulative_development_hours", prior.get("development_device_hours"))
    if consumed is None or not math.isfinite(consumed) or consumed < baseline_hours:
        raise ValueError("Prior run must account for at least the baseline development compute")
    if consumed >= budget["development_device_hours"]:
        raise RuntimeError("No development compute budget remains")
    if args.output_dir.exists():
        raise FileExistsError(f"Use a new output directory to preserve previous runs: {args.output_dir}")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    return config, manifest, rows, budget, baseline, consumed


def run_provenance(args, manifest, config):
    report = provenance(args, manifest, config)
    report["scripts"].update({str(p): digest(p) for p in (
        Path(__file__), Path(__file__).with_name("summarize_phase2.py"))})
    report.update(baseline_run_sha256=digest(args.baseline_dir / "run.json"),
                  prior_run_sha256=digest(args.prior_run))
    return report


def run_pilot(args):
    config, manifest, rows, budget, baseline, consumed = setup(args)
    previous = json.loads(args.prior_pilot.read_text())
    if previous["flat_sha256"] != manifest["outputs"]["flat.jsonl"]["sha256"]:
        raise ValueError("Prior pilot must use the same dataset")
    pilot_hours = previous.get("cumulative_pilot_hours", previous["elapsed_seconds"] / 3600)
    if not math.isfinite(pilot_hours) or not 0 <= pilot_hours < budget["pilot_device_hours"]:
        raise RuntimeError("No pilot compute budget remains")
    started = time.perf_counter()
    deadline = started + (budget["pilot_device_hours"] - pilot_hours) * 3600
    measurements = []
    settings = max(config["gru"], key=lambda c: c["hidden_size"])
    for context in config["destination_context"]:
        training, validation, preprocessing, scales = prepare(
            rows, manifest["folds"]["2023"], 2023, 3, context, True, internal=True)
        _, log = train_network(settings, preprocessing, training, 0, config["pilot_epochs"],
                               budget["batch_size"], budget["max_parameters_per_model"],
                               validation, scales, config["early_stopping_patience"], deadline, encoder="gru")
        measurements.append({"context": context, **log})
    steps = 0
    for year in config["development_years"]:
        fold = manifest["folds"][str(year)]
        steps += sum(math.ceil(fold["counts"][name]["rows"] / budget["batch_size"])
                     for name in ("internal_transfer_train", "transfer_train"))
    steps *= (len(config["gru"]) * len(config["seeds"]) * len(config["destination_context"]) *
              budget["max_transfer_epochs"])
    seconds_per_step = 2 * max(log["seconds"] / log["optimizer_steps"] for log in measurements)
    report = {**run_provenance(args, manifest, config), "measurements": measurements,
              "settings": settings, "optimizer_step_ceiling": steps,
              "seconds_per_step_with_2x_margin": seconds_per_step,
              "estimated_development_hours": steps * seconds_per_step / 3600,
              "prior_development_hours": consumed, "prior_pilot_sha256": digest(args.prior_pilot),
              "elapsed_seconds": time.perf_counter() - started}
    report["cumulative_pilot_hours"] = pilot_hours + report["elapsed_seconds"] / 3600
    args.output_dir.mkdir(parents=True)
    write_json(args.output_dir / "pilot.json", report)
    print(f"GRU pilot: estimated development ceiling {report['estimated_development_hours']:.3f} CPU hours", flush=True)
    return report


def reference_errors(args, baseline, manifest, indexed):
    """Validate and reuse preserved baseline predictions without repeating its search."""
    path = args.baseline_dir / "predictions.jsonl"
    if digest(path) != baseline["predictions_sha256"]:
        raise ValueError("Baseline predictions hash mismatch")
    variants = ("persistence", "mlp_h3_player", "mlp_h3_destination")
    groups = {}
    with path.open() as stream:
        for line in stream:
            record = json.loads(line)
            variant = record["variant"]
            if variant not in variants:
                continue
            if variant != "persistence" and record["configuration_index"] != baseline["selected"][variant]["configuration_index"]:
                continue
            groups.setdefault((variant, record["year"], record["seed"]), []).append(record)
    errors = {variant: {} for variant in variants}
    for variant in variants:
        for year in (2023, 2024):
            fold = manifest["folds"][str(year)]
            expected = fold["partitions"]["heldout"]
            heldout = [indexed[key] for key in expected]
            seed_errors = []
            for seed in ([0] if variant == "persistence" else manifest["config"]["seeds"]):
                records = groups[(variant, year, seed)]
                if [r["example_id"] for r in records] != expected:
                    raise ValueError("Baseline predictions do not match frozen evaluation rows/order")
                predictions = np.array([r["prediction"] for r in records])
                score = metrics(heldout, predictions, fold["evaluation_yards_scales_ddof0"])["primary_score"]
                fit = next(f for f in baseline["fits"] if f["variant"] == variant and f["year"] == year and
                           (variant == "persistence" or (f["seed"] == seed and
                            f["configuration_index"] == baseline["selected"][variant]["configuration_index"])))
                if not math.isclose(score, fit["metrics"]["primary_score"], rel_tol=0, abs_tol=1e-12):
                    raise ValueError("Baseline predictions do not reproduce recorded metrics")
                if variant != "persistence":
                    _, _, preprocessing, _ = prepare(indexed, fold, year, 3, variant.endswith("destination"), True)
                    if preprocessing.metadata() != fit["preprocessing"]:
                        raise ValueError("Baseline preprocessing differs from the matched GRU contract")
                seed_errors.append(score_errors(heldout, predictions, fold["evaluation_yards_scales_ddof0"]))
            errors[variant][year] = np.mean(seed_errors, axis=0)
    return errors


def order_diagnostic(result, rows, manifest, config, output_dir):
    folds, errors, logs = {}, {}, []
    for year in config["development_years"]:
        heldout = [rows[key] for key in manifest["folds"][str(year)]["partitions"]["heldout"]]
        subset = [row for row in heldout if history_depth(row) >= 2]
        if not subset:
            raise ValueError("Order diagnostic requires histories with at least two observed seasons")
        folds[year] = {"rows": subset}
    with (output_dir / "order_predictions.jsonl").open("w") as stream:
        for context in config["destination_context"]:
            variant = variant_name("gru", 3, context)
            index = result["selected"][variant]["configuration_index"]
            normal_errors, reversed_errors = {}, {}
            for year in config["development_years"]:
                _, _, preprocessing, scales = prepare(rows, manifest["folds"][str(year)], year, 3, context, True)
                subset = folds[year]["rows"]
                normal_errors[year], reversed_errors[year] = [], []
                for seed in config["seeds"]:
                    fit = next(f for f in result["fits"] if f["variant"] == variant and
                               f["configuration_index"] == index and f["year"] == year and f["seed"] == seed)
                    model = restore_checkpoint(fit)
                    normal = predict_network(model, preprocessing, subset)
                    reversed_predictions = predict_reversed(model, preprocessing, subset)
                    logs.append({"variant": variant, "year": year, "seed": seed, "rows": len(subset),
                                 "normal": metrics(subset, normal, scales),
                                 "reversed": metrics(subset, reversed_predictions, scales)})
                    normal_errors[year].append(score_errors(subset, normal, scales))
                    reversed_errors[year].append(score_errors(subset, reversed_predictions, scales))
                    save_predictions(stream, variant, index, seed, year, subset, reversed_predictions)
            errors[variant] = paired_interval(folds, {y: np.mean(v, axis=0) for y, v in normal_errors.items()},
                                              {y: np.mean(v, axis=0) for y, v in reversed_errors.items()},
                                              config["bootstrap_repetitions"])
    return {"protocol": "Inference-only reversal of all three complete calendar tokens, including offsets; no retraining. "
                        "Restricted to at least two observed history seasons. Positive reversed-minus-normal differences "
                        "favor chronological traversal; this is a sensitivity diagnostic, not a trained order ablation.",
            "fits": logs, "reversed_minus_normal": errors}


def run_development(args):
    config, manifest, rows, budget, baseline, consumed = setup(args)
    pilot = json.loads(args.pilot.read_text())
    current = run_provenance(args, manifest, config)
    for key in ("config_sha256", "dataset_manifest_sha256", "scripts", "baseline_run_sha256", "prior_run_sha256"):
        if pilot[key] != current[key]:
            raise ValueError("Rerun the pilot with the current implementation, configuration, data, and prior run")
    if pilot["estimated_development_hours"] > budget["development_device_hours"] - consumed:
        raise RuntimeError("Pilot estimate exceeds the remaining development budget")
    started = time.perf_counter()
    deadline = started + (budget["development_device_hours"] - consumed) * 3600
    errors = reference_errors(args, baseline, manifest, rows)
    args.output_dir.mkdir(parents=True)
    checkpoints = args.output_dir / "checkpoints"
    checkpoints.mkdir()
    result = {**current, "pilot_sha256": digest(args.pilot), "fits": [], "selected": {},
              "prior_development_hours": consumed, "cumulative_pilot_hours": pilot["cumulative_pilot_hours"]}
    folds = {year: {"rows": [rows[key] for key in manifest["folds"][str(year)]["partitions"]["heldout"]]}
             for year in config["development_years"]}
    write_json(args.output_dir / "run.json", result)
    with (args.output_dir / "predictions.jsonl").open("w") as stream:
        for context in config["destination_context"]:
            variant = variant_name("gru", 3, context)
            candidates, candidate_errors = [], {}
            for index, settings in enumerate(config["gru"]):
                logs, by_year_errors = [], {}
                for year in config["development_years"]:
                    fold = manifest["folds"][str(year)]
                    inner_train, inner_val, inner_pre, inner_scales = prepare(rows, fold, year, 3, context, True, True)
                    training, heldout, preprocessing, scales = prepare(rows, fold, year, 3, context, True)
                    seed_errors = []
                    for seed in config["seeds"]:
                        _, inner_log = train_network(settings, inner_pre, inner_train, seed,
                            budget["max_transfer_epochs"], budget["batch_size"], budget["max_parameters_per_model"],
                            inner_val, inner_scales, config["early_stopping_patience"], deadline, encoder="gru")
                        duration = inner_log["best_epoch"]
                        model, train_log = train_network(settings, preprocessing, training, seed, duration,
                            budget["batch_size"], budget["max_parameters_per_model"], deadline=deadline, encoder="gru")
                        predictions = predict_network(model, preprocessing, heldout)
                        checkpoint = checkpoints / f"{variant}_c{index}_{year}_s{seed}.pt"
                        torch.save({"state_dict": model.state_dict(), "encoder": "gru", "settings": settings,
                                    "preprocessing": preprocessing.metadata(), "duration": duration}, checkpoint)
                        log = {"variant": variant, "configuration_index": index, "settings": settings, "year": year,
                               "seed": seed, "duration": duration, "metrics": metrics(heldout, predictions, scales),
                               "training_metrics": metrics(training, predict_network(model, preprocessing, training), scales),
                               "inner_training": inner_log, "outer_training": train_log,
                               "preprocessing": preprocessing.metadata(), "inner_preprocessing": inner_pre.metadata(),
                               "checkpoint": str(checkpoint), "checkpoint_sha256": digest(checkpoint)}
                        result["fits"].append(log)
                        logs.append(log)
                        seed_errors.append(score_errors(heldout, predictions, scales))
                        save_predictions(stream, variant, index, seed, year, heldout, predictions)
                    by_year_errors[year] = np.mean(seed_errors, axis=0)
                by_year = {str(year): {"mean_score": float(np.mean([f["metrics"]["primary_score"] for f in logs if f["year"] == year])),
                                      "seed_score_std_ddof0": float(np.std([f["metrics"]["primary_score"] for f in logs if f["year"] == year]))}
                           for year in config["development_years"]}
                candidates.append({"configuration_index": index, "settings": settings, "by_year": by_year,
                                   "selection_score": float(np.mean([v["mean_score"] for v in by_year.values()]))})
                candidate_errors[index] = by_year_errors
                write_json(args.output_dir / "run.json", result)
                print(f"{variant} c{index}: {candidates[-1]['selection_score']:.4f}", flush=True)
            selected = min(candidates, key=lambda c: c["selection_score"])
            result["selected"][variant] = {**selected, "candidates": candidates}
            errors[variant] = candidate_errors[selected["configuration_index"]]
    pairs = [("gru_h3_player", "gru_h3_destination")]
    for context in config["destination_context"]:
        model = variant_name("gru", 3, context)
        pairs.extend(((variant_name("mlp", 3, context), model), ("persistence", model)))
    result["comparisons"] = {f"{model}_minus_{reference}": paired_interval(
        folds, errors[reference], errors[model], config["bootstrap_repetitions"]) for reference, model in pairs}
    result["order_diagnostic"] = order_diagnostic(result, rows, manifest, config, args.output_dir)
    result["elapsed_seconds"] = time.perf_counter() - started
    result["development_device_hours"] = result["elapsed_seconds"] / 3600
    result["cumulative_development_hours"] = consumed + result["development_device_hours"]
    if result["cumulative_development_hours"] > budget["development_device_hours"]:
        raise RuntimeError("Development compute budget exhausted")
    result["predictions_sha256"] = digest(args.output_dir / "predictions.jsonl")
    result["order_predictions_sha256"] = digest(args.output_dir / "order_predictions.jsonl")
    write_json(args.output_dir / "run.json", result)
    diagnostics(args.output_dir, args.dataset_dir)
    write_summary(args.output_dir / "summary.md", result, baseline)
    return result


def write_summary(path, result, baseline):
    lines = ["# Phase 3 scratch GRU development results", "", "Lower normalized yards MAE is better. 2025 was not evaluated.", "",
             "| Model | 2023 | 2024 | Equal-year mean |", "| --- | ---: | ---: | ---: |"]
    selected = {name: baseline["selected"][name] for name in ("mlp_h3_player", "mlp_h3_destination")}
    selected.update(result["selected"])
    for name, chosen in selected.items():
        lines.append(f"| {name} | {chosen['by_year']['2023']['mean_score']:.4f} | {chosen['by_year']['2024']['mean_score']:.4f} | {chosen['selection_score']:.4f} |")
    lines += ["", "Scores average seed errors, not ensemble predictions. Selection uses both development seasons.", "",
              "| Paired comparison | Difference | Athlete bootstrap 95% interval |", "| --- | ---: | --- |"]
    comparisons = {**result["comparisons"], **{f"reversed_minus_normal_{name}": value for name, value in
                   result["order_diagnostic"]["reversed_minus_normal"].items()}}
    for name, comparison in comparisons.items():
        low, high = comparison["athlete_bootstrap_95_percentile_interval"]
        lines.append(f"| {name} | {comparison['difference']:.4f} | [{low:.4f}, {high:.4f}] |")
    lines += ["", result["order_diagnostic"]["protocol"], "",
              "Intervals condition on selected configurations and exclude selection uncertainty.", "",
              f"Cumulative development CPU hours: {result['cumulative_development_hours']:.4f}.", "",
              "See run.json for parameter counts, per-position errors, seeds, learning curves, and provenance; diagnostics.json for history slices."]
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pilot", "development"))
    parser.add_argument("--config", type=Path, default=Path("config/phase3.json"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/processed/phase1"))
    parser.add_argument("--baseline-dir", type=Path, default=Path("outputs/phase2/development"))
    parser.add_argument("--prior-run", type=Path, required=True, help="Latest run.json accounting for cumulative development compute")
    parser.add_argument("--prior-pilot", type=Path, default=Path("outputs/phase2/pilot/pilot.json"))
    parser.add_argument("--pilot", type=Path, default=Path("outputs/phase3/pilot/pilot.json"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        (run_pilot if args.mode == "pilot" else run_development)(args)


if __name__ == "__main__":
    main()
