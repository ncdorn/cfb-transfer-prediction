"""Run sequential Phase 4 transfer-optimizer diagnostics with preserved matched controls."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from phase2_models import digest, load_dataset, metrics, player_state, predict_network, train_network
from run_phase2 import paired_interval, prepare, provenance, save_predictions, score_errors, variant_name, write_json
from run_phase3 import restore_checkpoint
from run_phase4 import save_checkpoint
from summarize_phase2 import diagnostics
from summarize_phase3 import prediction_groups
from summarize_phase4 import summarize as verify_phase4


def control_variant(family, initialization, context):
    return variant_name(family + ("_pretrained" if initialization == "pretrained" else ""), 3, context)


def diagnostic_variant(family, initialization, context, config):
    treatment = "decay" if "transfer_weight_decay" in config else "slow"
    return variant_name(f"{family}_{initialization}_{treatment}", 3, context)


def changed_settings(settings, config):
    changed = {**settings, "encoder_learning_rate_multiplier": config["encoder_learning_rate_multiplier"]}
    if "transfer_weight_decay" in config:
        changed["weight_decay"] = config["transfer_weight_decay"]
    return changed


def setup(args):
    config = json.loads(args.config.read_text())
    manifest, rows = load_dataset(args.dataset_dir)
    source = json.loads((args.pretraining_dir / "run.json").read_text())
    prior = json.loads(args.prior_run.read_text())
    budget = manifest["config"]["compute_budget"]
    if (config["development_years"] != [2023, 2024] or config["seeds"] != manifest["config"]["seeds"] or
            config["history_length"] != 3 or config["destination_context"] != [False, True]):
        raise ValueError("Diagnostic must retain the frozen years, seeds, history, and context ablation")
    if (config["device"] != "cpu" or config["cpu_threads"] != 1 or
            config["early_stopping_patience"] != source["config"]["early_stopping_patience"] or
            config["epochs"] != budget["max_transfer_epochs"] or
            not 1 <= config["pilot_epochs"] <= config["epochs"] or config["bootstrap_repetitions"] < 1 or
            isinstance(config["encoder_learning_rate_multiplier"], bool) or
            not 0 < config["encoder_learning_rate_multiplier"] < 1):
        raise ValueError("Invalid diagnostic learning-rate, device, or stopping budget")
    for run in (source, prior):
        if run["flat_sha256"] != manifest["outputs"]["flat.jsonl"]["sha256"] or run["test_2025_evaluated"]:
            raise ValueError("Source/prior runs must share the frozen dataset without 2025 evaluation")
    if source["dataset_manifest_sha256"] != digest(args.dataset_dir / "manifest.json"):
        raise ValueError("Pretraining source must use the identical dataset manifest")
    if any(source["config"][k] != config[k] for k in ("development_years", "seeds", "destination_context", "history_length")):
        raise ValueError("Diagnostic must preserve the pretraining source contract")
    grids = {family: source["config"][family] for family in ("mlp", "gru")}
    if any(not 1 <= len(grid) <= budget["max_configurations_per_architecture"] for grid in grids.values()):
        raise ValueError("Source grid exceeds the original configuration cap")
    prior_cap = budget["max_configurations_per_architecture"]
    if "budget_revision" in prior:
        if prior["pretraining_run_sha256"] != digest(args.pretraining_dir / "run.json"):
            raise ValueError("Prior diagnostic must belong to the same pretraining source")
        prior_cap = prior["budget_revision"]["revised_cap"]
    if "transfer_weight_decay" in config:
        if args.control_dir is None:
            raise ValueError("Regularization requires the preserved slower-encoder control run")
        control = json.loads((args.control_dir / "run.json").read_text())
        decay = config["transfer_weight_decay"]
        if (not math.isfinite(decay) or decay <= max(s["weight_decay"] for grid in grids.values() for s in grid) or
                "transfer_weight_decay" in control["config"] or
                control["config"]["encoder_learning_rate_multiplier"] != config["encoder_learning_rate_multiplier"] or
                control["pretraining_run_sha256"] != digest(args.pretraining_dir / "run.json") or
                control["test_2025_evaluated"] or prior["cumulative_development_hours"] < control["cumulative_development_hours"]):
            raise ValueError("Regularization must change only decay against the same slower-encoder controls")
    if config["revised_configuration_cap_per_variant"] != prior_cap + max(map(len, grids.values())):
        raise ValueError("Declare the targeted configuration-cap revision before training")
    consumed, pilot_hours = prior["cumulative_development_hours"], prior["cumulative_pilot_hours"]
    if not math.isfinite(consumed) or consumed < source["cumulative_development_hours"]:
        raise ValueError("Prior run must account for all Phase 4 development compute")
    if consumed >= budget["development_device_hours"]:
        raise RuntimeError("No development compute budget remains")
    if not math.isfinite(pilot_hours) or not 0 <= pilot_hours < budget["pilot_device_hours"]:
        raise RuntimeError("No pilot compute budget remains")
    if args.output_dir.exists():
        raise FileExistsError(f"Use a new output directory: {args.output_dir}")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    return config, manifest, rows, budget, source, consumed, pilot_hours, prior_cap


def source_states(source, family, index, year, seed):
    states, hashes = {}, {}
    for internal in (True, False):
        fits = [s for s in source["pretraining"] if all(s[k] == v for k, v in
                (("encoder", family), ("configuration_index", index), ("year", year), ("seed", seed), ("internal", internal)))]
        if len(fits) != 1:
            raise ValueError("Expected exactly one pretraining checkpoint per temporal boundary")
        states[internal] = player_state(restore_checkpoint(fits[0]))
        hashes[internal] = fits[0]["checkpoint_sha256"]
    return states, hashes


def prediction_errors(run, directory, manifest, rows, variants):
    groups = prediction_groups(directory, run)
    errors = {}
    for variant in variants:
        for index in range(len(run["selected"][variant]["candidates"])):
            by_year = {}
            for year in (2023, 2024):
                fold = manifest["folds"][str(year)]
                heldout = [rows[key] for key in fold["partitions"]["heldout"]]
                scales = fold["evaluation_yards_scales_ddof0"]
                seed_errors = []
                for seed in run["config"]["seeds"]:
                    records = groups[(variant, index, year, seed)]
                    if [r["example_id"] for r in records] != fold["partitions"]["heldout"]:
                        raise ValueError("Predictions differ from frozen evaluation rows/order")
                    predictions = np.array([r["prediction"] for r in records])
                    fit = next(f for f in run["fits"] if all(f.get(k) == v for k, v in
                               (("variant", variant), ("configuration_index", index), ("year", year), ("seed", seed))))
                    if metrics(heldout, predictions, scales) != fit["metrics"]:
                        raise ValueError("Predictions do not reproduce recorded metrics")
                    seed_errors.append(score_errors(heldout, predictions, scales))
                by_year[year] = np.mean(seed_errors, axis=0)
            errors[(variant, index)] = by_year
        errors[variant] = errors[(variant, run["selected"][variant]["configuration_index"])]
    return errors


def select_configurations(result, grids):
    for family, grid in grids.items():
        for initialization in ("scratch", "pretrained"):
            for context in (False, True):
                variant = diagnostic_variant(family, initialization, context, result["config"])
                candidates = []
                for index, settings in enumerate(grid):
                    fits = [f for f in result["fits"] if f["variant"] == variant and f["configuration_index"] == index]
                    by_year = {str(year): {
                        "mean_score": float(np.mean([f["metrics"]["primary_score"] for f in fits if f["year"] == year])),
                        "seed_score_std_ddof0": float(np.std([f["metrics"]["primary_score"] for f in fits if f["year"] == year]))}
                        for year in (2023, 2024)}
                    candidates.append({"configuration_index": index, "settings": settings, "by_year": by_year,
                                       "selection_score": float(np.mean([s["mean_score"] for s in by_year.values()]))})
                result["selected"][variant] = {**min(candidates, key=lambda c: c["selection_score"]), "candidates": candidates}


def verify_run(args):
    result = json.loads((args.output_dir / "run.json").read_text())
    manifest, rows = load_dataset(args.dataset_dir)
    if (result["test_2025_evaluated"] or result["dataset_manifest_sha256"] != digest(args.dataset_dir / "manifest.json") or
            result["pretraining_run_sha256"] != digest(args.pretraining_dir / "run.json") or
            result["baseline_run_sha256"] != digest(args.baseline_dir / "run.json") or
            result["sequence_run_sha256"] != digest(args.sequence_dir / "run.json")):
        raise ValueError("Diagnostic source/dataset hashes or 2025 guard differ")
    source = json.loads((args.pretraining_dir / "run.json").read_text())
    if "transfer_weight_decay" in result["config"]:
        if args.control_dir is None or result["control_run_sha256"] != digest(args.control_dir / "run.json"):
            raise ValueError("Regularization control run hash mismatch")
    sources = {(s["encoder"], s["configuration_index"], s["year"], s["seed"], s["internal"]): s
               for s in source["pretraining"]}
    groups = prediction_groups(args.output_dir, result)
    expected = {(diagnostic_variant(family, initialization, context, result["config"]), index, year, seed)
                for family in ("mlp", "gru") for initialization in ("scratch", "pretrained") for context in (False, True)
                for index in range(len(source["config"][family])) for year in (2023, 2024) for seed in result["config"]["seeds"]}
    seen = set()
    for fit in result["fits"]:
        key = tuple(fit[k] for k in ("variant", "configuration_index", "year", "seed"))
        if key not in expected or key in seen:
            raise ValueError("Unexpected or duplicate diagnostic fit")
        seen.add(key)
        family, index, year, seed = (fit[k] for k in ("encoder", "configuration_index", "year", "seed"))
        settings = changed_settings(source["config"][family][index], result["config"])
        fold = manifest["folds"][str(year)]
        context = fit["variant"].endswith("destination")
        _, heldout, pre, scales = prepare(rows, fold, year, 3, context, True)
        _, _, inner_pre, _ = prepare(rows, fold, year, 3, context, True, True)
        model = restore_checkpoint(fit)
        saved = torch.load(fit["checkpoint"], weights_only=True)
        expected_lineage = {"inner": None, "outer": None}
        if fit["initialization"] == "pretrained":
            expected_lineage = {name: sources[(family, index, year, seed, internal)]["checkpoint_sha256"]
                                for name, internal in (("inner", True), ("outer", False))}
            for internal in (True, False):
                checkpoint = sources[(family, index, year, seed, internal)]
                if digest(checkpoint["checkpoint"]) != checkpoint["checkpoint_sha256"]:
                    raise ValueError("Pretraining checkpoint hash mismatch")
        rates = {"player": settings["learning_rate"] * settings["encoder_learning_rate_multiplier"],
                 "transfer": settings["learning_rate"]}
        if (fit["settings"] != settings or saved["settings"] != settings or
                fit["preprocessing"] != pre.metadata() or saved["preprocessing"] != pre.metadata() or
                fit["inner_preprocessing"] != inner_pre.metadata() or
                fit["pretraining_lineage"] != expected_lineage or saved["pretraining_lineage"] != expected_lineage or
                saved["duration"] != fit["duration"] or fit["duration"] != fit["inner_training"]["best_epoch"] or
                any(fit[k]["optimizer_learning_rates"] != rates for k in ("inner_training", "outer_training"))):
            raise ValueError("Diagnostic checkpoint, optimizer, or temporal lineage mismatch")
        records = groups[key]
        predictions = np.array([r["prediction"] for r in records])
        if ([r["example_id"] for r in records] != fold["partitions"]["heldout"] or
                not np.array_equal(predict_network(model, pre, heldout), predictions) or
                metrics(heldout, predictions, scales) != fit["metrics"]):
            raise ValueError("Diagnostic checkpoint does not reproduce predictions/metrics exactly")
    if seen != expected or set(groups) != expected:
        raise ValueError("Incomplete diagnostic fits/predictions")
    return {"verified_transfer_checkpoints": len(seen), "test_2025_evaluated": False,
            "predictions_sha256": result["predictions_sha256"]}


def run(args):
    config, manifest, rows, budget, source, consumed, pilot_hours, prior_cap = setup(args)
    verification_started = time.perf_counter()
    source_verification = verify_phase4(args.pretraining_dir, args.baseline_dir, args.sequence_dir,
                                       args.dataset_dir, write_report=False)
    if "transfer_weight_decay" in config:
        verify_run(argparse.Namespace(**{**vars(args), "output_dir": args.control_dir}))
    verification_seconds = time.perf_counter() - verification_started
    grids = {family: [changed_settings(s, config) for s in source["config"][family]] for family in ("mlp", "gru")}
    prepared = {(year, context, internal): prepare(rows, manifest["folds"][str(year)], year, 3, context, True, internal)
                for year in (2023, 2024) for context in (False, True) for internal in (True, False)}
    pilot_started = time.perf_counter()
    pilot_deadline = pilot_started + (budget["pilot_device_hours"] - pilot_hours) * 3600
    measurements = []
    for family, grid in grids.items():
        index = max(range(len(grid)), key=lambda i: grid[i]["hidden_size"])
        states, _ = source_states(source, family, index, 2023, 0)
        train, val, pre, scales = prepared[(2023, True, True)]
        for initialization in ("scratch", "pretrained"):
            _, log = train_network(grid[index], pre, train, 0, config["pilot_epochs"], budget["batch_size"],
                budget["max_parameters_per_model"], val, scales, config["early_stopping_patience"], pilot_deadline,
                encoder=family, initial_player_state=states[True] if initialization == "pretrained" else None)
            measurements.append({"encoder": family, "initialization": initialization, **log})
    pilot_seconds = time.perf_counter() - pilot_started
    cumulative_pilot = pilot_hours + pilot_seconds / 3600
    steps = sum(len(grid) for grid in grids.values()) * 2 * len(config["seeds"]) * config["epochs"] * sum(
        math.ceil(len(part[0]) / budget["batch_size"]) for part in prepared.values())
    seconds_per_step = 2 * max(m["seconds"] / m["optimizer_steps"] for m in measurements)
    remaining = budget["development_device_hours"] - consumed - verification_seconds / 3600
    if cumulative_pilot > budget["pilot_device_hours"] or steps * seconds_per_step / 3600 > remaining:
        raise RuntimeError("Diagnostic pilot exceeds remaining compute budget")
    started = time.perf_counter()
    deadline = started + remaining * 3600
    args.output_dir.mkdir(parents=True)
    checkpoints = args.output_dir / "checkpoints"
    checkpoints.mkdir()
    result = {**provenance(args, manifest, config), "diagnostic_script_sha256": digest(__file__),
              "pretraining_run_sha256": digest(args.pretraining_dir / "run.json"),
              "baseline_run_sha256": digest(args.baseline_dir / "run.json"),
              "sequence_run_sha256": digest(args.sequence_dir / "run.json"), "prior_run_sha256": digest(args.prior_run),
              "control_run_sha256": digest(args.control_dir / "run.json") if "transfer_weight_decay" in config else None,
              "source_verification": source_verification, "source_verification_seconds": verification_seconds,
              "prior_development_hours": consumed, "cumulative_pilot_hours": cumulative_pilot,
              "pilot": {"measurements": measurements, "elapsed_seconds": pilot_seconds,
                        "optimizer_step_ceiling": steps, "estimated_development_hours_with_2x_margin": steps * seconds_per_step / 3600},
              "budget_revision": {"scope": "Three-season MLP/GRU, both initializations and context variants; transfer optimization only",
                                  "prior_cap": prior_cap,
                                  "revised_cap": config["revised_configuration_cap_per_variant"],
                                  "unchanged_limits": "Pretraining grid/checkpoints, parameters, epochs, seeds, data, and device hours"},
              "protocol": ("Exploratory predeclared stronger transfer weight decay, holding the slower encoder rate fixed. "
                           if "transfer_weight_decay" in config else
                           "Exploratory predeclared learning-rate split after original development inspection. ") +
                          "No warm-up, freezing, architecture, data, or target changes; no automatic model promotion.",
              "fits": [], "selected": {}, "reference_selected": {}, "comparisons": {}}
    write_json(args.output_dir / "run.json", result)
    with (args.output_dir / "predictions.jsonl").open("w") as stream:
        for family, grid in grids.items():
            for index, settings in enumerate(grid):
                for year in (2023, 2024):
                    for seed in config["seeds"]:
                        states, hashes = source_states(source, family, index, year, seed)
                        for initialization in ("scratch", "pretrained"):
                            lineage = {"inner": hashes[True], "outer": hashes[False]} if initialization == "pretrained" else {"inner": None, "outer": None}
                            for context in (False, True):
                                variant = diagnostic_variant(family, initialization, context, config)
                                train, val, inner_pre, inner_scales = prepared[(year, context, True)]
                                training, heldout, pre, scales = prepared[(year, context, False)]
                                _, inner_log = train_network(settings, inner_pre, train, seed, config["epochs"],
                                    budget["batch_size"], budget["max_parameters_per_model"], val, inner_scales,
                                    config["early_stopping_patience"], deadline, encoder=family,
                                    initial_player_state=states[True] if initialization == "pretrained" else None)
                                duration = inner_log["best_epoch"]
                                model, outer_log = train_network(settings, pre, training, seed, duration,
                                    budget["batch_size"], budget["max_parameters_per_model"], deadline=deadline, encoder=family,
                                    initial_player_state=states[False] if initialization == "pretrained" else None)
                                predictions = predict_network(model, pre, heldout)
                                path = checkpoints / f"{variant}_c{index}_{year}_s{seed}.pt"
                                fit = {"variant": variant, "encoder": family, "initialization": initialization,
                                       "configuration_index": index, "year": year, "seed": seed, "settings": settings,
                                       "duration": duration, "preprocessing": pre.metadata(),
                                       "inner_preprocessing": inner_pre.metadata(), "pretraining_lineage": lineage,
                                       "inner_training": inner_log, "outer_training": outer_log,
                                       "metrics": metrics(heldout, predictions, scales),
                                       "training_metrics": metrics(training, predict_network(model, pre, training), scales)}
                                fit.update(save_checkpoint(path, model, pre, settings, family, duration, pretraining_lineage=lineage))
                                result["fits"].append(fit)
                                save_predictions(stream, variant, index, seed, year, heldout, predictions)
                    write_json(args.output_dir / "run.json", result)
                print(f"{family} optimizer diagnostic c{index}: both folds, initializations, contexts, and all seeds complete", flush=True)
    select_configurations(result, grids)
    result["predictions_sha256"] = digest(args.output_dir / "predictions.jsonl")
    errors = prediction_errors(result, args.output_dir, manifest, rows, result["selected"])
    if "transfer_weight_decay" in config:
        control = json.loads((args.control_dir / "run.json").read_text())
        errors.update(prediction_errors(control, args.control_dir, manifest, rows, control["selected"]))
        result["reference_selected"].update(control["selected"])
    else:
        for family, directory in (("mlp", args.baseline_dir), ("gru", args.sequence_dir)):
            reference = json.loads((directory / "run.json").read_text())
            variants = [control_variant(family, "scratch", context) for context in (False, True)]
            errors.update(prediction_errors(reference, directory, manifest, rows, variants))
            result["reference_selected"].update({v: reference["selected"][v] for v in variants})
        errors.update(prediction_errors(source, args.pretraining_dir, manifest, rows, source["selected"]))
        result["reference_selected"].update(source["selected"])
    folds = {year: {"rows": prepared[(year, False, False)][1]} for year in (2023, 2024)}
    fixed = {}
    for family, grid in grids.items():
        for context in (False, True):
            for initialization in ("scratch", "pretrained"):
                control = (diagnostic_variant(family, initialization, context, {"encoder_learning_rate_multiplier": config["encoder_learning_rate_multiplier"]})
                           if "transfer_weight_decay" in config else control_variant(family, initialization, context))
                slow = diagnostic_variant(family, initialization, context, config)
                result["comparisons"][f"{slow}_minus_{control}"] = paired_interval(folds, errors[control], errors[slow], config["bootstrap_repetitions"])
                for index in range(len(grid)):
                    fixed[f"{slow}_minus_{control}_c{index}"] = paired_interval(
                        folds, errors[(control, index)], errors[(slow, index)], config["bootstrap_repetitions"])
            scratch, pretrained = (diagnostic_variant(family, initialization, context, config) for initialization in ("scratch", "pretrained"))
            result["comparisons"][f"{pretrained}_minus_{scratch}"] = paired_interval(
                folds, errors[scratch], errors[pretrained], config["bootstrap_repetitions"])
    result["matched_configuration_comparisons"] = fixed
    result["elapsed_seconds"] = verification_seconds + time.perf_counter() - started
    result["development_device_hours"] = result["elapsed_seconds"] / 3600
    result["cumulative_development_hours"] = consumed + result["development_device_hours"]
    if result["cumulative_development_hours"] > budget["development_device_hours"]:
        raise RuntimeError("Development compute budget exhausted")
    write_json(args.output_dir / "run.json", result)
    verification = verify_run(args)
    verification.update(run_sha256=digest(args.output_dir / "run.json"), script_sha256=digest(__file__))
    write_json(args.output_dir / "verification.json", verification)
    diagnostics(args.output_dir, args.dataset_dir)
    write_summary(args.output_dir / "summary.md", result)
    return result


def write_summary(path, result):
    title = "stronger weight-decay" if "transfer_weight_decay" in result["config"] else "slower-encoder"
    lines = [f"# Phase 4 {title} diagnostic", "", "Lower normalized yards MAE is better. 2025 was not evaluated.", "",
             "| Model | 2023 | 2024 | Equal-year mean |", "| --- | ---: | ---: | ---: |"]
    for name, selected in {**result["reference_selected"], **result["selected"]}.items():
        lines.append(f"| {name} | {selected['by_year']['2023']['mean_score']:.4f} | {selected['by_year']['2024']['mean_score']:.4f} | {selected['selection_score']:.4f} |")
    lines += ["", "| Paired comparison | Difference | Athlete bootstrap 95% interval |", "| --- | ---: | --- |"]
    for name, comparison in result["comparisons"].items():
        low, high = comparison["athlete_bootstrap_95_percentile_interval"]
        lines.append(f"| {name} | {comparison['difference']:.4f} | [{low:.4f}, {high:.4f}] |")
    lines += ["", result["protocol"], "", "Intervals condition on model selection and omit selection and repeated-tuning uncertainty.", "",
              f"Cumulative development CPU hours: {result['cumulative_development_hours']:.4f}."]
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "verify"))
    parser.add_argument("--config", type=Path, default=Path("config/phase4_finetuning_diagnostic.json"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/processed/phase1"))
    parser.add_argument("--baseline-dir", type=Path, default=Path("outputs/phase2/development"))
    parser.add_argument("--sequence-dir", type=Path, default=Path("outputs/phase3/development"))
    parser.add_argument("--pretraining-dir", type=Path, default=Path("outputs/phase4/development"))
    parser.add_argument("--control-dir", type=Path, help="Preserved slower-encoder run for a regularization follow-up")
    parser.add_argument("--prior-run", type=Path, default=Path("outputs/phase4/development/run.json"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.mode == "run":
            result = run(args)
            print(f"Verified {len(result['fits'])} new transfer checkpoints; cumulative CPU hours {result['cumulative_development_hours']:.4f}")
        else:
            torch.set_num_threads(1)
            print(json.dumps(verify_run(args), indent=2))


if __name__ == "__main__":
    main()
