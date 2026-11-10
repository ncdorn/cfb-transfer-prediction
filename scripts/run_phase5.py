"""Audit development ablations, retrain athlete-purged sensitivities, and freeze Phase 6."""

import argparse
import copy
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from build_phase1_dataset import evaluation_scales
from phase2_models import (POSITIONS, Network, digest, load_dataset, metrics, persistence,
                           predict_network, train_network)
from run_phase2 import prepare, save_predictions, score_errors, write_json
from run_phase3 import history_depth
from run_phase4 import corpus_summary, pretrain, pretraining_data, save_checkpoint
from summarize_phase2 import summarize
from summarize_phase3 import prediction_groups


def canonical_variant(variant):
    for suffix in ("_slow", "_decay"):
        variant = variant.replace(suffix, "")
    if variant.startswith(("mlp_h3_", "gru_h3_")):
        family, rest = variant.split("_", 1)
        return f"{family}_scratch_{rest}"
    return variant


def purged_fold(rows, fold, year):
    """Purge outer athletes everywhere, and inner validation athletes from inner fits."""
    result = copy.deepcopy(fold)
    parts = result["partitions"] = copy.deepcopy(fold["athlete_purged_partitions"])
    parts["heldout"] = fold["partitions"]["heldout"]
    outer_ids = {rows[k]["player_id"] for k in parts["heldout"]}
    for name, keys in parts.items():
        if name != "heldout" and any(rows[k]["player_id"] in outer_ids for k in keys):
            raise ValueError("Outer held-out athlete remains in purged training")
    inner_ids = {rows[k]["player_id"] for k in parts["internal_transfer_validation"]}
    for name in parts:
        if name.startswith("internal_") and name != "internal_transfer_validation":
            parts[name] = [k for k in parts[name] if rows[k]["player_id"] not in inner_ids]
    for prefix, boundary in (("", year), ("internal_", year - 1)):
        training = [rows[k] for k in parts[prefix + "transfer_train"]]
        heldout = [rows[k] for k in parts["heldout" if not prefix else "internal_transfer_validation"]]
        result[prefix + "evaluation_yards_scales_ddof0"] = evaluation_scales(training, heldout)
        if any(r["outcome_year"] >= boundary for r in training):
            raise ValueError("Purged temporal boundary violated")
    return result


def grouped_interval(folds, reference, model, repetitions, grouping):
    """Paired cluster bootstrap across years, retaining equal year/position weights."""
    def group(row):
        return row["player_id"] if grouping == "athlete" else row["example_id"].split(":", 3)[3]

    if grouping not in ("athlete", "destination") or repetitions < 1:
        raise ValueError("Invalid grouping or bootstrap repetitions")
    names = sorted({group(row) for fold in folds.values() for row in fold["rows"]})
    indices = {name: index for index, name in enumerate(names)}
    cells = []
    for year, fold in folds.items():
        difference = model[year] - reference[year]
        if difference.shape != (len(fold["rows"]),) or not np.isfinite(difference).all():
            raise ValueError("Invalid paired errors")
        for position in POSITIONS:
            mask = np.array([row["position"] == position for row in fold["rows"]])
            if not mask.any():
                raise ValueError("Paired primary score requires all positions in each year")
            groups = np.array([indices[group(row)] for row in fold["rows"]])[mask]
            cells.append((groups, difference[mask]))

    counts = np.column_stack([np.bincount(groups, minlength=len(names)) for groups, _ in cells])
    sums = np.column_stack([np.bincount(groups, weights=error, minlength=len(names)) for groups, error in cells])
    rng = np.random.default_rng(0)
    weights = np.empty((repetitions, len(names)))
    for index in range(repetitions):
        weights[index] = np.bincount(rng.integers(len(names), size=len(names)), minlength=len(names))
    denominators = weights @ counts
    valid = (denominators > 0).all(axis=1)
    samples = ((weights[valid] @ sums) / denominators[valid]).mean(axis=1)
    if int(valid.sum()) < math.ceil(repetitions * 0.95):
        raise ValueError("Too many bootstrap draws lack a required year/position cell")
    return {"difference": float((sums.sum(axis=0) / counts.sum(axis=0)).mean()), "grouping": grouping, "groups": len(names),
            "interval_95_percentile": np.quantile(samples, [0.025, 0.975]).tolist(),
            "requested_draws": repetitions, "valid_draws": len(samples), "undefined_draws": int((~valid).sum()),
            "interpretation": "Conditional on selected configurations; excludes selection and repeated-tuning uncertainty."}


def restore_model(fit, pre, encoder):
    if digest(fit["checkpoint"]) != fit["checkpoint_sha256"]:
        raise ValueError("Checkpoint hash mismatch")
    saved = torch.load(fit["checkpoint"], weights_only=True)
    settings = saved["settings"]
    model = Network(pre.history_length * 7 + 4, 12 if pre.context else 0, settings["hidden_size"], encoder,
                    settings.get("fusion_hidden_layers", 1), settings.get("player_hidden_layers", 2))
    model.load_state_dict(saved["state_dict"])
    if saved["preprocessing"] != pre.metadata() or saved["duration"] != fit["duration"] or settings != fit["settings"]:
        raise ValueError("Checkpoint preprocessing/settings/duration mismatch")
    return model


def load_sources(config, manifest, rows):
    """Verify selected predictions from each preserved run; never trust summary scores."""
    sources, candidates, arrays = {}, {}, {}
    for directory_name in config["source_runs"]:
        directory = Path(directory_name)
        run = json.loads((directory / "run.json").read_text())
        if (run["test_2025_evaluated"] or run["flat_sha256"] != manifest["outputs"]["flat.jsonl"]["sha256"] or
                run["config"]["development_years"] != [2023, 2024] or run["config"]["seeds"] != config["seeds"]):
            raise ValueError("Source run has different data, development years or seeds")
        sources[directory_name] = {"run_sha256": digest(directory / "run.json"),
                                   "predictions_sha256": run["predictions_sha256"]}
        groups = prediction_groups(directory, run)
        choices = [(name, selected["configuration_index"]) for name, selected in run.get("selected", {}).items()]
        diagnostic = "treatments" in run["config"]
        if diagnostic:
            if run["duration_selection"] != "chronological_internal":
                raise ValueError("Only chronological diagnostic durations are eligible for selection")
            choices = [(setting["name"], index) for index, setting in enumerate(run["config"]["treatments"])]
        if any(f.get("variant") == "persistence" for f in run["fits"]):
            choices.insert(0, ("persistence", 0))
        for variant, index in choices:
            name = directory.name + "/" + variant
            if name in candidates:
                raise ValueError("Source candidate name collision")
            family = ("mlp" if diagnostic else "boosted_tree" if variant.startswith("boosted_tree_")
                      else variant.split("_")[0])
            canonical = "mlp_h1_destination" if diagnostic else canonical_variant(variant)
            neural = family in ("mlp", "gru")
            selected_fits, by_year, year_arrays, training_logs = [], {}, {}, []
            for year in (2023, 2024):
                fold = manifest["folds"][str(year)]
                seeds = config["seeds"] if neural else [0]
                predictions, scores = [], []
                for seed in seeds:
                    records = groups[(variant, index, year, seed)]
                    if [r["example_id"] for r in records] != fold["partitions"]["heldout"]:
                        raise ValueError("Source predictions differ from frozen held-out rows/order")
                    heldout = [rows[k] for k in fold["partitions"]["heldout"]]
                    predicted = np.array([r["prediction"] for r in records])
                    measured = metrics(heldout, predicted, fold["evaluation_yards_scales_ddof0"])
                    fit_name = "treatment" if diagnostic else "variant"
                    fits = [f for f in run["fits"] if f.get(fit_name) == variant and f["year"] == year and
                            f.get("seed", 0) == seed and (diagnostic or f.get("configuration_index", 0) == index)]
                    if len(fits) != 1:
                        raise ValueError("Missing or duplicate source fit")
                    fit = dict(fits[0])
                    expected_metrics = fit["metrics"]["development"] if diagnostic else fit["metrics"]
                    if measured != expected_metrics:
                        raise ValueError("Source prediction metrics do not reproduce")
                    if family != "persistence":
                        fit["duration"] = fit["epochs"] if diagnostic else fit["duration"]
                    training_logs.extend(fit[stage] for stage in ("inner_training", "outer_training", "training_log")
                                         if isinstance(fit.get(stage), dict))
                    selected_fits.append({k: fit[k] for k in ("year", "seed", "duration", "settings", "checkpoint", "checkpoint_sha256") if k in fit})
                    predictions.append(predicted)
                    scores.append(measured["primary_score"])
                year_arrays[year] = np.array(predictions)
                by_year[str(year)] = {"mean_score": float(np.mean(scores)), "seed_scores": scores,
                                      "seed_score_std_ddof0": float(np.std(scores))}
            candidates[name] = {"source_dir": directory_name, "variant": variant, "canonical_variant": canonical,
                                "configuration_index": index, "encoder": family, "fits": selected_fits,
                                "settings": selected_fits[0].get("settings"), "by_year": by_year,
                                "capacity_and_compute": {
                                    "parameter_counts": sorted({log["parameters"] for log in training_logs if "parameters" in log}),
                                    "selected_transfer_optimizer_steps": sum(log.get("optimizer_steps", 0) for log in training_logs),
                                    "selected_transfer_training_seconds": sum(log.get("seconds", 0) for log in training_logs),
                                    "scope": "Selected transfer fits including internal duration selection; excludes pretraining and rejected settings"},
                                "selection_score": float(np.mean([v["mean_score"] for v in by_year.values()]))}
            arrays[name] = year_arrays
        print(f"Verified development predictions: {directory}", flush=True)
    return sources, candidates, arrays


def selected_suite(candidates):
    suite = {}
    for name, candidate in candidates.items():
        variant = candidate["canonical_variant"]
        if variant not in suite or candidate["selection_score"] < candidates[suite[variant]]["selection_score"]:
            suite[variant] = name
    return suite


def comparisons(suite):
    pairs = [("persistence", name) for name in suite if name != "persistence"]
    for name in suite:
        if name.endswith("destination"):
            pairs.append((name.replace("destination", "player"), name))
        if "_pretrained_" in name:
            pairs.append((name.replace("_pretrained_", "_scratch_"), name))
        if name.startswith("gru_"):
            pairs.append((name.replace("gru_", "mlp_", 1), name))
        if name.startswith("mlp_scratch_h3_"):
            pairs.append((name.replace("_scratch_h3_", "_h1_"), name))
    return [(reference, model) for reference, model in pairs if reference in suite]


def analyze(manifest, rows, suite, arrays, repetitions, fold_overrides=None):
    folds, errors, report = {}, {name: {} for name in suite}, {}
    for year in (2023, 2024):
        fold = (fold_overrides or manifest["folds"])[str(year)]
        heldout = [rows[k] for k in fold["partitions"]["heldout"]]
        scales = fold["evaluation_yards_scales_ddof0"]
        folds[year] = {"rows": heldout}
        for name, key in suite.items():
            predictions = arrays[key][year]
            errors[name][year] = np.mean([score_errors(heldout, prediction, scales) for prediction in predictions], axis=0)
            train_athletes = {rows[k]["player_id"] for k in fold["partitions"]["transfer_train"]}
            pre_athletes = {rows[k]["player_id"] for k in fold["partitions"]["pretraining"]}
            slices = {
                "all": np.ones(len(heldout), dtype=bool),
                "complete_input": np.array([all(r["history_mask"][-2:]) and all(r["destination_mask"]) for r in heldout]),
                "unseen_in_transfer": np.array([r["player_id"] not in train_athletes for r in heldout]),
                "unseen_in_both_corpora": np.array([r["player_id"] not in train_athletes | pre_athletes for r in heldout]),
                "zero_history": np.array([history_depth(r) == 0 for r in heldout]),
                "one_history": np.array([history_depth(r) == 1 for r in heldout]),
                "two_or_more_history": np.array([history_depth(r) >= 2 for r in heldout])}
            per_slice = {}
            for label, mask in slices.items():
                subset = [r for r, keep in zip(heldout, mask) if keep]
                summaries = [summarize(subset, prediction[mask]) for prediction in predictions]
                score = (float(np.mean([metrics(subset, prediction[mask], scales)["primary_score"] for prediction in predictions]))
                         if {r["position"] for r in subset} == set(POSITIONS) else None)
                per_slice[label] = {"rows": len(subset), "primary_score": score, "by_seed": summaries}
            report.setdefault(name, {})[str(year)] = per_slice
    paired, complete_paired = {}, {}
    complete_masks = {year: np.array([all(r["history_mask"][-2:]) and all(r["destination_mask"]) for r in fold["rows"]])
                      for year, fold in folds.items()}
    complete_folds = {year: {"rows": [r for r, keep in zip(fold["rows"], complete_masks[year]) if keep]} for year, fold in folds.items()}
    complete_supported = all({r["position"] for r in fold["rows"]} == set(POSITIONS) for fold in complete_folds.values())
    for reference, model in comparisons(suite):
        paired[f"{model}_minus_{reference}"] = {
            grouping: grouped_interval(folds, errors[reference], errors[model], repetitions, grouping)
            for grouping in ("athlete", "destination")}
        if complete_supported:
            complete_paired[f"{model}_minus_{reference}"] = {
                grouping: grouped_interval(complete_folds,
                    {year: error[complete_masks[year]] for year, error in errors[reference].items()},
                    {year: error[complete_masks[year]] for year, error in errors[model].items()}, repetitions, grouping)
                for grouping in ("athlete", "destination")}
    return {"models": report, "paired_differences": paired, "complete_input_paired_differences": complete_paired,
            "complete_input_primary_supported": complete_supported}


def run_sensitivity(config, manifest, rows, candidates, suite, directory, deadline):
    budget = manifest["config"]["compute_budget"]
    folds = {str(year): purged_fold(rows, manifest["folds"][str(year)], year) for year in (2023, 2024)}
    source = json.loads(Path(config["pretraining_run"]).read_text())
    variants = {name: key for name, key in suite.items() if "_h3_" in name and name.startswith(("mlp_", "gru_"))}
    result = {"fits": [], "pretraining": [], "folds": folds, "arrays": {}, "suite": {name: name for name in variants}}
    checkpoint_dir, pretrain_dir = directory / "checkpoints", directory / "pretraining"
    checkpoint_dir.mkdir()
    pretrain_dir.mkdir()
    states = {}
    with (directory / "predictions.jsonl").open("w") as stream:
        for variant, key in variants.items():
            candidate = candidates[key]
            family, index = candidate["encoder"], candidate["configuration_index"]
            context, pretrained = variant.endswith("destination"), "_pretrained_" in variant
            result["arrays"][variant] = {}
            for year in (2023, 2024):
                fold = folds[str(year)]
                training, heldout, pre, scales = prepare(rows, fold, year, 3, context, True)
                inner_train, inner_val, inner_pre, inner_scales = prepare(rows, fold, year, 3, context, True, True)
                predictions = []
                for seed in config["seeds"]:
                    lineage = {"inner": None, "outer": None}
                    initial = {}
                    if pretrained:
                        for internal in (True, False):
                            state_key = (family, index, year, seed, internal)
                            if state_key not in states:
                                states[state_key] = pretrain(rows, fold, year, internal, family, source["config"][family][index],
                                    index, seed, config, budget, deadline, pretrain_dir)
                                result["pretraining"].append(states[state_key][1])
                            initial[internal], record = states[state_key]
                            lineage["inner" if internal else "outer"] = record["checkpoint_sha256"]
                    _, inner_log = train_network(candidate["settings"], inner_pre, inner_train, seed,
                        budget["max_transfer_epochs"], budget["batch_size"], budget["max_parameters_per_model"],
                        inner_val, inner_scales, config["early_stopping_patience"], deadline, encoder=family,
                        initial_player_state=initial.get(True))
                    duration = inner_log["best_epoch"]
                    model, log = train_network(candidate["settings"], pre, training, seed, duration,
                        budget["batch_size"], budget["max_parameters_per_model"], deadline=deadline, encoder=family,
                        initial_player_state=initial.get(False))
                    prediction = predict_network(model, pre, heldout)
                    fit = {"variant": variant, "encoder": family, "source_candidate": key,
                           "configuration_index": index, "year": year, "seed": seed, "settings": candidate["settings"],
                           "duration": duration, "preprocessing": pre.metadata(), "inner_preprocessing": inner_pre.metadata(),
                           "inner_training": inner_log, "outer_training": log, "pretraining_lineage": lineage,
                           "metrics": metrics(heldout, prediction, scales)}
                    fit.update(save_checkpoint(checkpoint_dir / f"{variant}_{year}_s{seed}.pt", model, pre,
                                               candidate["settings"], family, duration, pretraining_lineage=lineage))
                    result["fits"].append(fit)
                    predictions.append(prediction)
                    save_predictions(stream, variant, index, seed, year, heldout, prediction)
                result["arrays"][variant][year] = np.array(predictions)
            print(f"Athlete-purged {variant}: both years and all seeds complete", flush=True)
    # Persistence is refitted on the same purged transfer cohort and uses purged scales.
    result["arrays"]["persistence"] = {}
    result["suite"]["persistence"] = "persistence"
    for year in (2023, 2024):
        parts = folds[str(year)]["partitions"]
        result["arrays"]["persistence"][year] = persistence(
            [rows[k] for k in parts["transfer_train"]], [rows[k] for k in parts["heldout"]])[0][None, :, :]
    result["analysis"] = analyze(manifest, rows, result["suite"], result.pop("arrays"),
                                 config["bootstrap_repetitions"], folds)
    result["predictions_sha256"] = digest(directory / "predictions.jsonl")
    return result


def freeze(candidates, suite, config):
    models = {}
    pretraining = json.loads(Path(config["pretraining_run"]).read_text())
    for variant, key in suite.items():
        candidate = candidates[key]
        durations = {str(seed): math.ceil(np.mean([fit["duration"] for fit in candidate["fits"] if fit.get("seed") == seed]))
                     for seed in config["seeds"] if any(fit.get("seed") == seed and "duration" in fit for fit in candidate["fits"])}
        record = {"source_candidate": key, "configuration_index": candidate["configuration_index"],
                  "settings": candidate["settings"], "encoder": candidate["encoder"],
                  "history_length": 1 if "_h1_" in variant else 3,
                  "destination_context": variant.endswith("destination"), "transfer_epochs_by_seed": durations,
                  "development_selection_score": candidate["selection_score"]}
        if "_pretrained_" in variant:
            fits = [fit for fit in pretraining["pretraining"] if fit["encoder"] == candidate["encoder"] and
                    fit["configuration_index"] == candidate["configuration_index"]]
            record["pretraining_settings"] = pretraining["config"][candidate["encoder"]][candidate["configuration_index"]]
            record["pretraining_epochs_by_seed"] = {str(seed): math.ceil(np.mean([fit["duration"] for fit in fits if fit["seed"] == seed]))
                                                    for seed in config["seeds"]}
        models[variant] = record
    champion = min((name for name in suite if name != "persistence"), key=lambda name: candidates[suite[name]]["selection_score"])
    return {"models": models, "champion": champion, "seeds": config["seeds"], "selection_rule": config["selection_rule"],
            "duration_rule": config["duration_rule"], "dataset_version": "retrospective-v1", "cutoff": "August 1 00:00 UTC",
            "preprocessing_rule": "Fit neural player/target moments on same-school outcomes through 2024, destination moments on 2021–2024 transfers; tabular moments on transfers only. Preserve masks and position heads. Fit final evaluation scales on full 2021–2024 transfer training labels.",
            "final_refit_rule": "Use only 2021–2024 transfer outcomes and permitted same-school outcomes through 2024. Initialize all models afresh, transfer only pretrained player weights, and use frozen per-seed durations without 2025 early stopping. Report mean seed errors, not ensemble errors.",
            "human_contract": config["human_contract"], "test_2025_evaluated": False,
            "limitations": ["Retrospective destination knowledge and historical position timing remain unverified",
                            "Selection and sequential tuning uncertainty are not included in bootstrap intervals",
                            "Robustness results are descriptive and do not select new settings"]}


def human_benchmark(audit, manifest, rows, suite, arrays, repetitions):
    coverage = {str(year): {p: {"eligible": sum(rows[k]["position"] == p for k in manifest["folds"][str(year)]["partitions"]["heldout"]),
                               "verified_covered": {"count": 0, "yards": 0}} for p in POSITIONS} for year in (2023, 2024)}
    sources = {source["id"]: source for source in audit["sources"]}
    projections, seen = {}, set()
    for record in audit.get("projections", []):
        year, position, key = record["outcome_year"], record["position"], record["example_id"]
        if year not in (2023, 2024) or key not in manifest["folds"][str(year)]["partitions"]["heldout"] or key in seen:
            raise ValueError("Human projection is outside development held-out rows or duplicated")
        seen.add(key)
        source = sources[record["source_id"]]
        snapshot = source["archived_version"]
        if (not source["eligible"] or snapshot["capture_timestamp"] >= f"{year}0801000000" or
                record["snapshot_sha256"] != snapshot["sha256"] or digest(snapshot["path"]) != snapshot["sha256"] or
                position != rows[key]["position"]):
            raise ValueError("Unverified human projection timing/snapshot/matching")
        projections.setdefault((year, position), []).append(record)
    results = {}
    for (year, position), records in projections.items():
        fold = manifest["folds"][str(year)]
        indices = [fold["partitions"]["heldout"].index(record["example_id"]) for record in records]
        for target, label in enumerate(("count", "yards")):
            eligible = [i for i, record in enumerate(records) if record["target_mask"][target]]
            coverage[str(year)][position]["verified_covered"][label] = len(eligible)
            if not eligible:
                continue
            selected = [indices[i] for i in eligible]
            values = np.array([rows[records[i]["example_id"]]["targets"][target] for i in eligible])
            forecasts = np.array([records[i]["prediction"][target] for i in eligible], dtype=float)[None, :]
            if not np.isfinite(forecasts).all():
                raise ValueError("Nonfinite human forecast")
            predictions = {"human": forecasts,
                           "gru": arrays[suite["gru_scratch_h3_player"]][year][:, selected, target],
                           "persistence": arrays[suite["persistence"]][year][:, selected, target]}
            cell = {"example_ids": [records[i]["example_id"] for i in eligible], "models": {}, "paired": {}}
            errors = {}
            for model, prediction in predictions.items():
                error = prediction - values
                errors[model] = np.abs(error).mean(axis=0)
                cell["models"][model] = {"n": len(eligible), "mae": float(np.abs(error).mean()),
                                          "rmse": float(np.sqrt((error ** 2).mean()))}
            for reference, model in (("persistence", "human"), ("human", "gru"), ("persistence", "gru")):
                difference = errors[model] - errors[reference]
                interval = None
                if len(eligible) >= 2:
                    rng = np.random.default_rng(0)
                    samples = difference[rng.integers(len(eligible), size=(repetitions, len(eligible)))].mean(axis=1)
                    interval = np.quantile(samples, [0.025, 0.975]).tolist()
                cell["paired"][f"{model}_minus_{reference}"] = {
                    "mae_difference": float(difference.mean()), "athlete_interval_95": interval,
                    "normalized_yards_difference": float(difference.mean() / fold["evaluation_yards_scales_ddof0"][position]) if target == 1 else None,
                    "uncertainty_status": "Conditional paired athlete bootstrap" if interval else "Unavailable: only one independent athlete"}
            results[f"{year}/{position}/{label}"] = cell
    if len(seen) != audit["verified_projections"]:
        raise ValueError("Human verified projection count differs")
    return {"audit": audit, "coverage": coverage, "covered_target_metrics": results,
            "status": "partial_coverage" if results else "unavailable_unverified_versions_or_horizons",
            "primary_score": None, "primary_score_status": "Unavailable: human sources do not cover all four positions in both years"}


def run(args):
    if args.output_dir.exists():
        raise FileExistsError(f"Use a new output directory: {args.output_dir}")
    config = json.loads(args.config.read_text())
    manifest, rows = load_dataset(args.dataset_dir)
    if config["development_years"] != [2023, 2024] or config["seeds"] != [0, 1, 2]:
        raise ValueError("Phase 5 requires frozen development years and seeds")
    budget = manifest["config"]["compute_budget"]
    if (config["seeds"] != manifest["config"]["seeds"] or config["bootstrap_repetitions"] < 1 or
            config["early_stopping_patience"] < 1 or
            not 1 <= config["pilot_epochs"] <= min(budget["max_transfer_epochs"], budget["max_pretraining_epochs"])):
        raise ValueError("Invalid Phase 5 seeds, bootstrap, patience or pilot duration")
    prior_path = Path(config["prior_run"])
    prior = json.loads(prior_path.read_text())
    if prior["test_2025_evaluated"] or prior["flat_sha256"] != manifest["outputs"]["flat.jsonl"]["sha256"]:
        raise ValueError("Prior run must preserve development data and the 2025 guard")
    consumed = prior["cumulative_development_hours"]
    if consumed >= budget["development_device_hours"]:
        raise RuntimeError("No development compute remains")
    human_audit = json.loads(Path(config["human_audit"]).read_text())
    if not human_audit["sources"]:
        raise ValueError("Human source audit is empty")
    started = time.perf_counter()
    deadline = started + (budget["development_device_hours"] - consumed) * 3600
    sources, candidates, arrays = load_sources(config, manifest, rows)
    suite = selected_suite(candidates)
    frozen = freeze(candidates, suite, config)
    humans = human_benchmark(human_audit, manifest, rows, suite, arrays, config["bootstrap_repetitions"])
    args.output_dir.mkdir(parents=True)
    write_json(args.output_dir / "declared_contract.json", frozen)
    # Measure both encoders including the larger same-school fits before sensitivity training.
    pilot_started = time.perf_counter()
    measurements = []
    fold = purged_fold(rows, manifest["folds"]["2024"], 2024)
    training, _, pre, _ = prepare(rows, fold, 2024, 3, False, True)
    corpus = [rows[k] for k in fold["partitions"]["pretraining"]]
    for family in ("mlp", "gru"):
        candidate = max((c for c in candidates.values() if c["encoder"] == family and "_h3_" in c["canonical_variant"]),
                        key=lambda c: c["settings"]["hidden_size"])
        for part in (training, corpus):
            _, log = train_network(candidate["settings"], pre, part, 0, config["pilot_epochs"],
                                   budget["batch_size"], budget["max_parameters_per_model"], deadline=deadline, encoder=family)
            measurements.append(log)
    pilot_seconds = time.perf_counter() - pilot_started
    cumulative_pilot = prior.get("cumulative_pilot_hours", 0) + pilot_seconds / 3600
    variants = [name for name in suite if "_h3_" in name and name.startswith(("mlp_", "gru_"))]
    # Conservative ceiling includes two pretraining boundaries per pretrained variant, duration selection and refits.
    step_ceiling = 0
    for year in (2023, 2024):
        parts = purged_fold(rows, manifest["folds"][str(year)], year)["partitions"]
        for name in variants:
            step_ceiling += sum(math.ceil(len(parts[key]) / budget["batch_size"]) * budget["max_transfer_epochs"]
                                for key in ("transfer_train", "internal_transfer_train"))
            if "_pretrained_" in name:
                step_ceiling += sum(math.ceil(len(parts[key]) / budget["batch_size"]) * budget["max_pretraining_epochs"]
                                    for key in ("pretraining", "pretraining_duration_train", "internal_pretraining", "internal_pretraining_duration_train"))
    step_ceiling *= len(config["seeds"])
    estimate = step_ceiling * max(log["seconds"] / log["optimizer_steps"] for log in measurements) * 2 / 3600
    if cumulative_pilot > budget["pilot_device_hours"] or estimate > (deadline - time.perf_counter()) / 3600:
        raise RuntimeError("Phase 5 pilot exceeds remaining compute allowance")
    sensitivity = run_sensitivity(config, manifest, rows, candidates, suite, args.output_dir, deadline)
    analysis = analyze(manifest, rows, suite, arrays, config["bootstrap_repetitions"])
    original_suite = selected_suite({name: candidate for name, candidate in candidates.items()
                                    if candidate["source_dir"] in config["source_runs"][:3]})
    original_analysis = analyze(manifest, rows, original_suite, arrays, config["bootstrap_repetitions"])
    overlap = {str(year): {name: corpus_summary([rows[k] for k in manifest["folds"][str(year)]["partitions"][name]],
                                               [rows[k] for k in manifest["folds"][str(year)]["partitions"]["heldout"]])
                          for name in ("transfer_train", "pretraining", "internal_transfer_train", "internal_pretraining")}
               for year in (2023, 2024)}
    result = {"created_at": datetime.now(timezone.utc).isoformat(), "config": config, "config_sha256": digest(args.config),
              "script_sha256": digest(__file__), "dataset_manifest_sha256": digest(args.dataset_dir / "manifest.json"),
              "flat_sha256": manifest["outputs"]["flat.jsonl"]["sha256"], "source_runs": sources,
              "prior_run_sha256": digest(prior_path), "prior_development_hours": consumed,
              "cumulative_pilot_hours": cumulative_pilot, "pilot": {"measurements": measurements,
                  "optimizer_step_ceiling": step_ceiling, "estimated_hours_with_2x_margin": estimate},
              "candidates": candidates, "suite": suite, "analysis": analysis, "original_suite": original_suite,
              "original_matched_analysis": original_analysis, "overlap": overlap,
              "sensitivity": sensitivity, "human_benchmark": {**humans, "audit_sha256": digest(config["human_audit"])},
              "test_2025_evaluated": False}
    result["elapsed_seconds"] = time.perf_counter() - started
    result["development_device_hours"] = (result["elapsed_seconds"] - pilot_seconds) / 3600
    result["cumulative_development_hours"] = consumed + result["development_device_hours"]
    if result["cumulative_development_hours"] > budget["development_device_hours"]:
        raise RuntimeError("Development compute allowance exhausted")
    write_json(args.output_dir / "run.json", result)
    frozen.update({"phase5_run_sha256": digest(args.output_dir / "run.json"), "source_runs": sources,
                   "dataset_manifest_sha256": result["dataset_manifest_sha256"], "flat_sha256": result["flat_sha256"],
                   "human_audit_sha256": result["human_benchmark"]["audit_sha256"]})
    write_json(args.output_dir / "frozen_contract.json", frozen)
    write_summary(args.output_dir / "summary.md", result, frozen)
    write_json(args.output_dir / "verification.json", verify(args.output_dir, args.dataset_dir))
    return result


def verify(directory, dataset_dir):
    result = json.loads((directory / "run.json").read_text())
    frozen = json.loads((directory / "frozen_contract.json").read_text())
    manifest, rows = load_dataset(dataset_dir)
    if (result["test_2025_evaluated"] or frozen["test_2025_evaluated"] or
            result["dataset_manifest_sha256"] != digest(dataset_dir / "manifest.json") or
            frozen["phase5_run_sha256"] != digest(directory / "run.json") or
            digest(directory / "predictions.jsonl") != result["sensitivity"]["predictions_sha256"]):
        raise ValueError("Phase 5 artifact/dataset hash or 2025 guard mismatch")
    if (digest(result["config"]["human_audit"]) != result["human_benchmark"]["audit_sha256"] or
            frozen["human_audit_sha256"] != result["human_benchmark"]["audit_sha256"]):
        raise ValueError("Frozen human-source audit hash mismatch")
    for source_dir, hashes in result["source_runs"].items():
        for name, field in (("run.json", "run_sha256"), ("predictions.jsonl", "predictions_sha256")):
            if digest(Path(source_dir) / name) != hashes[field]:
                raise ValueError("Preserved source hash mismatch")
    expected_frozen = freeze(result["candidates"], result["suite"], result["config"])
    if any(frozen.get(k) != value for k, value in expected_frozen.items()):
        raise ValueError("Frozen model selection or durations differ")
    groups = prediction_groups(directory, result["sensitivity"])
    expected = {(variant, result["candidates"][result["suite"][variant]]["configuration_index"], year, seed)
                for variant in result["sensitivity"]["suite"] if variant != "persistence"
                for year in (2023, 2024) for seed in result["config"]["seeds"]}
    pretraining_sources = {tuple(record[k] for k in ("encoder", "configuration_index", "year", "seed", "internal")): record
                           for record in result["sensitivity"]["pretraining"]}
    seen = set()
    for fit in result["sensitivity"]["fits"]:
        year = fit["year"]
        fold = purged_fold(rows, manifest["folds"][str(year)], year)
        _, heldout, pre, scales = prepare(rows, fold, year, 3, fit["variant"].endswith("destination"), True)
        _, _, inner_pre, _ = prepare(rows, fold, year, 3, pre.context, True, True)
        key = tuple(fit[k] for k in ("variant", "configuration_index", "year", "seed"))
        if key not in expected or key in seen or fit["inner_preprocessing"] != inner_pre.metadata() or fit["duration"] != fit["inner_training"]["best_epoch"]:
            raise ValueError("Sensitivity duplicate fit or inner preprocessing/duration mismatch")
        seen.add(key)
        records = groups[key]
        predictions = np.array([r["prediction"] for r in records])
        model = restore_model(fit, pre, fit["encoder"])
        lineage = {"inner": None, "outer": None}
        if "_pretrained_" in fit["variant"]:
            lineage = {label: pretraining_sources[(fit["encoder"], fit["configuration_index"], year, fit["seed"], internal)]["checkpoint_sha256"]
                       for label, internal in (("inner", True), ("outer", False))}
        if fit["pretraining_lineage"] != lineage or torch.load(fit["checkpoint"], weights_only=True)["pretraining_lineage"] != lineage:
            raise ValueError("Sensitivity pretraining lineage mismatch")
        if ([r["example_id"] for r in records] != fold["partitions"]["heldout"] or
                not np.array_equal(predictions, predict_network(model, pre, heldout)) or
                fit["metrics"] != metrics(heldout, predictions, scales)):
            raise ValueError("Sensitivity checkpoint does not reproduce predictions/metrics")
    if set(groups) != seen or seen != expected:
        raise ValueError("Unexpected sensitivity predictions")
    for record in result["sensitivity"]["pretraining"]:
        if digest(record["checkpoint"]) != record["checkpoint_sha256"] or digest(record["manifest"]) != record["manifest_sha256"]:
            raise ValueError("Purged pretraining checkpoint/manifest hash mismatch")
        fold = purged_fold(rows, manifest["folds"][str(record["year"])], record["year"])
        prefix = "internal_" if record["internal"] else ""
        heldout = [rows[k] for k in fold["partitions"]["internal_transfer_validation" if prefix else "heldout"]]
        train, validation, refit, selector_pre, scales = pretraining_data(rows, fold, record["year"], record["internal"])
        _, _, pre, _ = prepare(rows, fold, record["year"], 3, False, True, record["internal"])
        saved = torch.load(record["checkpoint"], weights_only=True)
        expected_manifest = {k: v for k, v in record.items() if k not in ("manifest", "manifest_sha256")}
        if (json.loads(Path(record["manifest"]).read_text()) != expected_manifest or
                record["boundary_exclusive"] != record["year"] - int(record["internal"]) or
                record["selector_preprocessing"] != selector_pre.metadata() or record["selector_yards_scales_ddof0"] != scales or
                record["preprocessing"] != pre.metadata() or saved["preprocessing"] != pre.metadata() or
                saved["duration"] != record["duration"] or record["duration"] != record["selector_training"]["best_epoch"] or
                saved["boundary_exclusive"] != record["boundary_exclusive"] or
                saved["corpus_ids_sha256"] != record["corpus"]["example_ids_sha256"]):
            raise ValueError("Purged pretraining temporal/preprocessing mismatch")
        for name, part in (("duration_train", train), ("duration_validation", validation), ("corpus", refit)):
            if record[name] != corpus_summary(part, heldout):
                raise ValueError("Purged pretraining corpus mismatch")
    return {"run_sha256": digest(directory / "run.json"), "frozen_contract_sha256": digest(directory / "frozen_contract.json"),
            "verified_transfer_checkpoints": len(seen), "verified_pretraining_checkpoints": len(result["sensitivity"]["pretraining"]),
            "test_2025_evaluated": False}


def write_summary(path, result, frozen):
    lines = ["# Phase 5 development robustness and frozen selection", "", "2025 remains unevaluated. Lower is better.", "",
             "| Model | 2023 | 2024 | Equal-year mean |", "| --- | ---: | ---: | ---: |"]
    for variant, key in result["suite"].items():
        candidate = result["candidates"][key]
        lines.append(f"| {variant} | {candidate['by_year']['2023']['mean_score']:.4f} | {candidate['by_year']['2024']['mean_score']:.4f} | {candidate['selection_score']:.4f} |")
    lines += ["", "The original matched-history comparison is retained separately in original_matched_analysis; optimizer follow-ups remain exploratory.", "",
              "## Capacity and selected transfer compute", "",
              "| Model | Parameters | Optimizer steps | Training seconds |", "| --- | ---: | ---: | ---: |"]
    for variant, key in result["suite"].items():
        compute = result["candidates"][key].get("capacity_and_compute")
        if compute and compute["parameter_counts"]:
            lines.append(f"| {variant} | {', '.join(map(str, compute['parameter_counts']))} | {compute['selected_transfer_optimizer_steps']} | {compute['selected_transfer_training_seconds']:.2f} |")
    lines += ["", "Compute above includes selected transfer duration selection and refits; pretraining and rejected settings are excluded. The run records cumulative compute separately.", "",
              "## Matched complete-input subset", "",
              "| Model | 2023 | 2024 |", "| --- | ---: | ---: |"]
    for variant in result["suite"]:
        scores = [result["analysis"]["models"][variant][str(year)]["complete_input"]["primary_score"] for year in (2023, 2024)]
        if all(score is not None for score in scores):
            lines.append(f"| {variant} | {scores[0]:.4f} | {scores[1]:.4f} |")
    lines += ["", f"Frozen champion: **{frozen['champion']}**.", "", "## Athlete-purged sensitivity", "",
              "All preprocessing and both pretraining boundaries are refitted. Settings are fixed before the sensitivity.", "",
              "| Model | 2023 | 2024 | Equal-year mean |", "| --- | ---: | ---: | ---: |"]
    for variant, years in result["sensitivity"]["analysis"]["models"].items():
        scores = [years[str(year)]["all"]["primary_score"] for year in (2023, 2024)]
        lines.append(f"| {variant} | {scores[0]:.4f} | {scores[1]:.4f} | {np.mean(scores):.4f} |")
    lines += ["", "## Paired development differences", "", "Intervals condition on selection and omit repeated-tuning uncertainty.", "",
              "| Comparison | Difference | Athlete 95% interval | Destination 95% interval |", "| --- | ---: | --- | --- |"]
    for name, pair in result["analysis"]["paired_differences"].items():
        a, d = (pair[group]["interval_95_percentile"] for group in ("athlete", "destination"))
        lines.append(f"| {name} | {pair['athlete']['difference']:+.4f} | [{a[0]:+.4f}, {a[1]:+.4f}] | [{d[0]:+.4f}, {d[1]:+.4f}] |")
    lines += ["", "## Human benchmark", "", f"Status: {result['human_benchmark']['status']}. Audit evidence, matching exclusions, coverage and supported target errors are in run.json. The four-position primary score is unavailable because coverage is incomplete. Single-player comparisons have no sampling interval. Source, matching and scoring rules are frozen in frozen_contract.json.", "",
              "History, complete-input, unseen-player, seed and per-target metrics are in run.json. Complete-input results evaluate the same fitted models on a shared subset; no transformations are refitted for that evaluation-only slice.", "",
              f"Cumulative development CPU hours: {result['cumulative_development_hours']:.4f}."]
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "verify"))
    parser.add_argument("--config", type=Path, default=Path("config/phase5.json"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/processed/phase1"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/phase5/development"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        if args.mode == "run":
            result = run(args)
            print(f"Phase 5 frozen; cumulative development CPU hours {result['cumulative_development_hours']:.4f}")
        else:
            print(json.dumps(verify(args.output_dir, args.dataset_dir), indent=2))


if __name__ == "__main__":
    main()
