"""Pretrain player encoders on same-school transitions, then fine-tune on development transfers."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from build_phase1_dataset import evaluation_scales
from phase2_models import (Preprocessor, digest, load_dataset, metrics, partition, player_state,
                           predict_network, train_network)
from run_phase2 import (paired_interval, prepare, provenance, save_predictions, score_errors,
                        variant_name, write_json)
from summarize_phase2 import diagnostics
from summarize_phase3 import prediction_groups


def setup(args):
    config = json.loads(args.config.read_text())
    manifest, rows = load_dataset(args.dataset_dir)
    budget = manifest["config"]["compute_budget"]
    if (config["development_years"] != [2023, 2024] or config["seeds"] != manifest["config"]["seeds"] or
            config["history_length"] != 3 or config["destination_context"] != [False, True]):
        raise ValueError("Phase 4 must retain the frozen years, seeds, history, and context ablation")
    if config["device"] != "cpu" or config["cpu_threads"] != 1:
        raise ValueError("Phase 4 requires single-threaded CPU training")
    if (not 1 <= config["pilot_epochs"] <= min(budget["max_pretraining_epochs"], budget["max_transfer_epochs"]) or
            config["early_stopping_patience"] < 1 or config["bootstrap_repetitions"] < 1):
        raise ValueError("Invalid epoch or diagnostic budget")
    references = {family: json.loads((directory / "run.json").read_text())
                  for family, directory in (("mlp", args.baseline_dir), ("gru", args.sequence_dir))}
    prior = json.loads(args.prior_run.read_text())
    flat_hash = manifest["outputs"]["flat.jsonl"]["sha256"]
    for run in (*references.values(), prior):
        if run["flat_sha256"] != flat_hash or run["test_2025_evaluated"]:
            raise ValueError("Reference/prior runs must share the dataset without 2025 evaluation")
    if references["gru"]["baseline_run_sha256"] != digest(args.baseline_dir / "run.json"):
        raise ValueError("Sequence reference must preserve the supplied MLP baseline")
    for family, reference in references.items():
        if (config[family] != reference["config"][family] or
                not 1 <= len(config[family]) <= budget["max_configurations_per_architecture"] or
                any(config[key] != reference["config"][key] for key in
                    ("seeds", "development_years", "early_stopping_patience"))):
            raise ValueError("Pretrained and scratch models must have identical grids, seeds, and stopping budgets")
    consumed = prior.get("cumulative_development_hours", prior.get("development_device_hours"))
    reference_hours = references["gru"]["cumulative_development_hours"]
    if consumed is None or not math.isfinite(consumed) or consumed < reference_hours:
        raise ValueError("Prior run must account for all scratch development compute")
    if consumed >= budget["development_device_hours"]:
        raise RuntimeError("No development compute budget remains")
    if args.output_dir.exists():
        raise FileExistsError(f"Use a new output directory to preserve previous runs: {args.output_dir}")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    return config, manifest, rows, budget, references, consumed


def run_provenance(args, manifest, config):
    report = provenance(args, manifest, config)
    report["scripts"].update({str(path): digest(path) for path in (
        Path(__file__), Path(__file__).with_name("build_phase1_dataset.py"),
        Path(__file__).with_name("summarize_phase2.py"), Path(__file__).with_name("summarize_phase3.py"))})
    report.update(baseline_run_sha256=digest(args.baseline_dir / "run.json"),
                  sequence_run_sha256=digest(args.sequence_dir / "run.json"),
                  prior_run_sha256=digest(args.prior_run))
    return report


def pretraining_data(rows, fold, year, internal=False):
    """The duration selector and refit have distinct, nested chronological boundaries."""
    prefix = "internal_" if internal else ""
    boundary = year - int(internal)
    training = partition(rows, fold, prefix + "pretraining_duration_train", boundary - 1)
    validation = partition(rows, fold, prefix + "pretraining_duration_validation", boundary)
    refit = partition(rows, fold, prefix + "pretraining", boundary)
    if any(row["outcome_year"] != boundary - 1 for row in validation):
        raise ValueError("Pretraining validation must be the last permitted outcome season")
    train_ids, val_ids, refit_ids = ({r["example_id"] for r in part} for part in (training, validation, refit))
    if train_ids & val_ids or train_ids | val_ids != refit_ids:
        raise ValueError("Pretraining duration partitions must disjointly cover the permitted corpus")
    if any(row["cohort"] != "same_school" for row in refit):
        raise ValueError("Pretraining accepts only audited same-school transitions")
    preprocessing = Preprocessor().fit(training, [], 3, False)
    preprocessing.fit_player_partition = prefix + "pretraining_duration_train"
    preprocessing.fit_destination_partition = None
    return training, validation, refit, preprocessing, evaluation_scales(training, validation)


def corpus_summary(rows, heldout):
    heldout_ids = {r["player_id"] for r in heldout}
    ids = [r["example_id"] for r in rows]
    return {"rows": len(rows), "athletes": len({r["player_id"] for r in rows}),
            "outcome_years": sorted({r["outcome_year"] for r in rows}),
            "example_ids": ids, "example_ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            "heldout_overlap_athletes": len(heldout_ids & {r["player_id"] for r in rows}),
            "heldout_overlap_rows": sum(r["player_id"] in heldout_ids for r in rows)}


def save_checkpoint(path, model, preprocessing, settings, encoder, duration, **lineage):
    saved = {"state_dict": model.state_dict(), "preprocessing": preprocessing.metadata(),
             "settings": settings, "encoder": encoder, "duration": duration, **lineage}
    torch.save(saved, path)
    return {"checkpoint": str(path), "checkpoint_sha256": digest(path)}


def pretrain(rows, fold, year, internal, family, settings, index, seed, config, budget, deadline, directory):
    training, validation, refit, selector_pre, scales = pretraining_data(rows, fold, year, internal)
    _, selector_log = train_network(settings, selector_pre, training, seed, budget["max_pretraining_epochs"],
        budget["batch_size"], budget["max_parameters_per_model"], validation, scales,
        config["early_stopping_patience"], deadline, encoder=family)
    # Refit transformations on the permitted corpus, exactly as in the scratch comparisons.
    _, heldout, preprocessing, _ = prepare(rows, fold, year, 3, False, True, internal)
    duration = selector_log["best_epoch"]
    model, refit_log = train_network(settings, preprocessing, refit, seed, duration,
        budget["batch_size"], budget["max_parameters_per_model"], deadline=deadline, encoder=family)
    name = f"{family}_c{index}_{year}_{'internal' if internal else 'outer'}_s{seed}"
    report = {"encoder": family, "configuration_index": index, "settings": settings, "year": year,
              "internal": internal, "seed": seed, "duration": duration,
              "boundary_exclusive": year - int(internal), "selector_training": selector_log,
              "refit_training": refit_log, "selector_preprocessing": selector_pre.metadata(),
              "preprocessing": preprocessing.metadata(), "selector_yards_scales_ddof0": scales,
              "duration_train": corpus_summary(training, heldout),
              "duration_validation": corpus_summary(validation, heldout),
              "corpus": corpus_summary(refit, heldout),
              "transfer_validation": corpus_summary(heldout, heldout)}
    checkpoint = directory / f"{name}.pt"
    report.update(save_checkpoint(checkpoint, model, preprocessing, settings, family, duration,
                                 boundary_exclusive=report["boundary_exclusive"],
                                 corpus_ids_sha256=report["corpus"]["example_ids_sha256"]))
    manifest_path = directory / f"{name}.json"
    write_json(manifest_path, report)
    report.update(manifest=str(manifest_path), manifest_sha256=digest(manifest_path))
    return player_state(model), report


def reference_errors(args, manifest, rows, references):
    """Verify all matched scratch predictions and preprocessing before reusing them."""
    errors = {}
    for family, directory in (("mlp", args.baseline_dir), ("gru", args.sequence_dir)):
        run = references[family]
        groups = prediction_groups(directory, run)
        for context in (False, True):
            variant = variant_name(family, 3, context)
            for index, settings in enumerate(run["config"][family]):
                by_year = {}
                for year in (2023, 2024):
                    fold = manifest["folds"][str(year)]
                    _, heldout, pre, scales = prepare(rows, fold, year, 3, context, True)
                    _, _, inner_pre, _ = prepare(rows, fold, year, 3, context, True, True)
                    seed_errors = []
                    for seed in run["config"]["seeds"]:
                        fit = next(f for f in run["fits"] if all(f.get(k) == v for k, v in
                                   (("variant", variant), ("configuration_index", index), ("year", year), ("seed", seed))))
                        records = groups[(variant, index, year, seed)]
                        if [r["example_id"] for r in records] != fold["partitions"]["heldout"]:
                            raise ValueError("Scratch predictions differ from frozen evaluation rows/order")
                        prediction = np.array([r["prediction"] for r in records])
                        if (metrics(heldout, prediction, scales) != fit["metrics"] or fit["settings"] != settings or
                                pre.metadata() != fit["preprocessing"] or inner_pre.metadata() != fit["inner_preprocessing"]):
                            raise ValueError("Scratch metrics or preprocessing differ from the matched contract")
                        seed_errors.append(score_errors(heldout, prediction, scales))
                    by_year[year] = np.mean(seed_errors, axis=0)
                errors[(variant, index)] = by_year
            errors[variant] = errors[(variant, run["selected"][variant]["configuration_index"])]
    return errors


def run_pilot(args):
    config, manifest, rows, budget, references, consumed = setup(args)
    previous = json.loads(args.prior_pilot.read_text())
    if previous["flat_sha256"] != manifest["outputs"]["flat.jsonl"]["sha256"]:
        raise ValueError("Prior pilot must use the same dataset")
    pilot_hours = previous["cumulative_pilot_hours"]
    if not math.isfinite(pilot_hours) or not 0 <= pilot_hours < budget["pilot_device_hours"]:
        raise RuntimeError("No pilot compute budget remains")
    started = time.perf_counter()
    deadline = started + (budget["pilot_device_hours"] - pilot_hours) * 3600
    measurements = []
    fold = manifest["folds"]["2023"]
    for family in ("mlp", "gru"):
        settings = max(config[family], key=lambda c: c["hidden_size"])
        train, val, _, pre, scales = pretraining_data(rows, fold, 2023, True)
        model, log = train_network(settings, pre, train, 0, config["pilot_epochs"], budget["batch_size"],
            budget["max_parameters_per_model"], val, scales, config["early_stopping_patience"], deadline, encoder=family)
        measurements.append({"encoder": family, "stage": "pretraining", **log})
        for context in config["destination_context"]:
            train, val, pre, scales = prepare(rows, fold, 2023, 3, context, True, True)
            _, log = train_network(settings, pre, train, 0, config["pilot_epochs"], budget["batch_size"],
                budget["max_parameters_per_model"], val, scales, config["early_stopping_patience"], deadline,
                encoder=family, initial_player_state=player_state(model))
            measurements.append({"encoder": family, "stage": "fine_tuning", "context": context, **log})
    steps = 0
    for family in ("mlp", "gru"):
        family_steps = 0
        for year in config["development_years"]:
            counts = manifest["folds"][str(year)]["counts"]
            family_steps += sum(math.ceil(counts[k]["rows"] / budget["batch_size"])
                                for k in ("internal_pretraining_duration_train", "internal_pretraining",
                                          "pretraining_duration_train", "pretraining")) * budget["max_pretraining_epochs"]
            family_steps += len(config["destination_context"]) * sum(
                math.ceil(counts[k]["rows"] / budget["batch_size"])
                for k in ("internal_transfer_train", "transfer_train")) * budget["max_transfer_epochs"]
        steps += family_steps * len(config[family]) * len(config["seeds"])
    seconds_per_step = 2 * max(log["seconds"] / log["optimizer_steps"] for log in measurements)
    report = {**run_provenance(args, manifest, config), "measurements": measurements,
              "optimizer_step_ceiling": steps, "seconds_per_step_with_2x_margin": seconds_per_step,
              "estimated_development_hours": steps * seconds_per_step / 3600,
              "prior_development_hours": consumed, "prior_pilot_sha256": digest(args.prior_pilot),
              "elapsed_seconds": time.perf_counter() - started}
    report["cumulative_pilot_hours"] = pilot_hours + report["elapsed_seconds"] / 3600
    args.output_dir.mkdir(parents=True)
    write_json(args.output_dir / "pilot.json", report)
    print(f"Phase 4 pilot: development ceiling {report['estimated_development_hours']:.3f} CPU hours", flush=True)
    return report


def run_development(args):
    config, manifest, rows, budget, references, consumed = setup(args)
    pilot = json.loads(args.pilot.read_text())
    current = run_provenance(args, manifest, config)
    for key in ("config_sha256", "dataset_manifest_sha256", "scripts", "baseline_run_sha256",
                "sequence_run_sha256", "prior_run_sha256"):
        if pilot[key] != current[key]:
            raise ValueError("Rerun the pilot with the current implementation, configuration, data, and prior run")
    if pilot["estimated_development_hours"] > budget["development_device_hours"] - consumed:
        raise RuntimeError("Pilot estimate exceeds the remaining development budget")
    started = time.perf_counter()
    deadline = started + (budget["development_device_hours"] - consumed) * 3600
    errors = reference_errors(args, manifest, rows, references)
    args.output_dir.mkdir(parents=True)
    checkpoints = args.output_dir / "checkpoints"
    checkpoints.mkdir()
    pretraining_dir = args.output_dir / "pretraining"
    pretraining_dir.mkdir()
    result = {**current, "pilot_sha256": digest(args.pilot), "fits": [], "pretraining": [], "selected": {},
              "prior_development_hours": consumed, "cumulative_pilot_hours": pilot["cumulative_pilot_hours"],
              "reference_selected": {name: chosen for family, run in references.items()
                                     for name, chosen in run["selected"].items() if name.startswith(family + "_h3_")}}
    folds = {year: {"rows": [rows[key] for key in manifest["folds"][str(year)]["partitions"]["heldout"]]}
             for year in config["development_years"]}
    write_json(args.output_dir / "run.json", result)
    with (args.output_dir / "predictions.jsonl").open("w") as stream:
        for family in ("mlp", "gru"):
            for index, settings in enumerate(config[family]):
                for year in config["development_years"]:
                    fold = manifest["folds"][str(year)]
                    for seed in config["seeds"]:
                        inner_state, inner_source = pretrain(rows, fold, year, True, family, settings, index, seed,
                                                            config, budget, deadline, pretraining_dir)
                        outer_state, outer_source = pretrain(rows, fold, year, False, family, settings, index, seed,
                                                            config, budget, deadline, pretraining_dir)
                        result["pretraining"].extend((inner_source, outer_source))
                        for context in config["destination_context"]:
                            variant = variant_name(family + "_pretrained", 3, context)
                            train, val, inner_pre, inner_scales = prepare(rows, fold, year, 3, context, True, True)
                            training, heldout, pre, scales = prepare(rows, fold, year, 3, context, True)
                            _, inner_log = train_network(settings, inner_pre, train, seed, budget["max_transfer_epochs"],
                                budget["batch_size"], budget["max_parameters_per_model"], val, inner_scales,
                                config["early_stopping_patience"], deadline, encoder=family, initial_player_state=inner_state)
                            duration = inner_log["best_epoch"]
                            model, outer_log = train_network(settings, pre, training, seed, duration,
                                budget["batch_size"], budget["max_parameters_per_model"], deadline=deadline,
                                encoder=family, initial_player_state=outer_state)
                            prediction = predict_network(model, pre, heldout)
                            path = checkpoints / f"{variant}_c{index}_{year}_s{seed}.pt"
                            log = {"variant": variant, "encoder": family, "configuration_index": index,
                                   "settings": settings, "year": year, "seed": seed, "duration": duration,
                                   "inner_training": inner_log, "outer_training": outer_log,
                                   "preprocessing": pre.metadata(), "inner_preprocessing": inner_pre.metadata(),
                                   "inner_pretraining_checkpoint_sha256": inner_source["checkpoint_sha256"],
                                   "pretraining_checkpoint_sha256": outer_source["checkpoint_sha256"],
                                   "metrics": metrics(heldout, prediction, scales),
                                   "training_metrics": metrics(training, predict_network(model, pre, training), scales)}
                            log.update(save_checkpoint(path, model, pre, settings, family, duration,
                                                       pretraining_checkpoint_sha256=outer_source["checkpoint_sha256"]))
                            result["fits"].append(log)
                            save_predictions(stream, variant, index, seed, year, heldout, prediction)
                    write_json(args.output_dir / "run.json", result)
                print(f"{family} pretrained c{index}: both folds and all seeds complete", flush=True)
    groups = {}
    for fit in result["fits"]:
        groups.setdefault((fit["variant"], fit["configuration_index"]), []).append(fit)
    records = [json.loads(line) for line in (args.output_dir / "predictions.jsonl").read_text().splitlines()]
    predictions = {}
    for record in records:
        key = tuple(record[k] for k in ("variant", "configuration_index", "year", "seed"))
        predictions.setdefault(key, []).append(record["prediction"])
    for family in ("mlp", "gru"):
        for context in config["destination_context"]:
            variant = variant_name(family + "_pretrained", 3, context)
            candidates = []
            for index, settings in enumerate(config[family]):
                fits = groups[(variant, index)]
                by_year = {str(year): {
                    "mean_score": float(np.mean([f["metrics"]["primary_score"] for f in fits if f["year"] == year])),
                    "seed_score_std_ddof0": float(np.std([f["metrics"]["primary_score"] for f in fits if f["year"] == year]))}
                    for year in config["development_years"]}
                candidates.append({"configuration_index": index, "settings": settings, "by_year": by_year,
                                   "selection_score": float(np.mean([v["mean_score"] for v in by_year.values()]))})
                errors[(variant, index)] = {year: np.mean([score_errors(folds[year]["rows"],
                    np.array(predictions[(variant, index, year, seed)]),
                    manifest["folds"][str(year)]["evaluation_yards_scales_ddof0"]) for seed in config["seeds"]], axis=0)
                    for year in config["development_years"]}
            selected = min(candidates, key=lambda c: c["selection_score"])
            result["selected"][variant] = {**selected, "candidates": candidates}
            errors[variant] = errors[(variant, selected["configuration_index"])]
    pairs = []
    for family in ("mlp", "gru"):
        pairs.append((variant_name(family + "_pretrained", 3, False), variant_name(family + "_pretrained", 3, True)))
        for context in config["destination_context"]:
            pairs.append((variant_name(family, 3, context), variant_name(family + "_pretrained", 3, context)))
    for context in config["destination_context"]:
        pairs.append((variant_name("mlp_pretrained", 3, context), variant_name("gru_pretrained", 3, context)))
    result["comparisons"] = {f"{model}_minus_{reference}": paired_interval(
        folds, errors[reference], errors[model], config["bootstrap_repetitions"]) for reference, model in pairs}
    result["matched_configuration_comparisons"] = {}
    for family in ("mlp", "gru"):
        for context in config["destination_context"]:
            scratch = variant_name(family, 3, context)
            pretrained = variant_name(family + "_pretrained", 3, context)
            for index in range(len(config[family])):
                result["matched_configuration_comparisons"][f"{pretrained}_minus_{scratch}_c{index}"] = paired_interval(
                    folds, errors[(scratch, index)], errors[(pretrained, index)], config["bootstrap_repetitions"])
    result["elapsed_seconds"] = time.perf_counter() - started
    result["development_device_hours"] = result["elapsed_seconds"] / 3600
    result["cumulative_development_hours"] = consumed + result["development_device_hours"]
    if result["cumulative_development_hours"] > budget["development_device_hours"]:
        raise RuntimeError("Development compute budget exhausted")
    result["predictions_sha256"] = digest(args.output_dir / "predictions.jsonl")
    write_json(args.output_dir / "run.json", result)
    diagnostics(args.output_dir, args.dataset_dir)
    write_summary(args.output_dir / "summary.md", result)
    return result


def write_summary(path, result):
    lines = ["# Phase 4 pretraining development results", "", "Lower normalized yards MAE is better. 2025 was not evaluated.", "",
             "| Model | 2023 | 2024 | Equal-year mean |", "| --- | ---: | ---: | ---: |"]
    for name, chosen in {**result["reference_selected"], **result["selected"]}.items():
        lines.append(f"| {name} | {chosen['by_year']['2023']['mean_score']:.4f} | {chosen['by_year']['2024']['mean_score']:.4f} | {chosen['selection_score']:.4f} |")
    lines += ["", "Scores average seed errors, not ensemble predictions.", "",
              "| Paired comparison | Difference | Athlete bootstrap 95% interval |", "| --- | ---: | --- |"]
    for name, comparison in result["comparisons"].items():
        low, high = comparison["athlete_bootstrap_95_percentile_interval"]
        lines.append(f"| {name} | {comparison['difference']:.4f} | [{low:.4f}, {high:.4f}] |")
    lines += ["", "Negative differences favor the first model. Intervals condition on selected configurations and exclude selection uncertainty.", "",
              f"Development CPU hours: {result['development_device_hours']:.4f}; cumulative: {result['cumulative_development_hours']:.4f}.", "",
              "See run.json and pretraining/*.json for separate pretraining/fine-tuning compute, corpus IDs, overlaps, curves, and lineage."]
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pilot", "development"))
    parser.add_argument("--config", type=Path, default=Path("config/phase4.json"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/processed/phase1"))
    parser.add_argument("--baseline-dir", type=Path, default=Path("outputs/phase2/development"))
    parser.add_argument("--sequence-dir", type=Path, default=Path("outputs/phase3/development"))
    parser.add_argument("--prior-run", type=Path, required=True, help="Latest run.json accounting for cumulative development compute")
    parser.add_argument("--prior-pilot", type=Path, default=Path("outputs/phase3/pilot/pilot.json"))
    parser.add_argument("--pilot", type=Path, default=Path("outputs/phase4/pilot/pilot.json"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        (run_pilot if args.mode == "pilot" else run_development)(args)


if __name__ == "__main__":
    main()
