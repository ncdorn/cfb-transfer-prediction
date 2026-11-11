"""Regular-season rate development runner: R2 `pilot`, R3 `development` and checkpoint `verify`.

The pilot validates the executable configuration, enumerates every R3 fit with its optimizer-step
ceiling, and times short MLP/GRU runs to estimate development compute. It saves timing only: no
validation or held-out error is written or printed. Development runs the frozen R3 comparisons on
the 2023/2024 folds; verify reloads every checkpoint and reproduces predictions, masks and scores.
2025 is never touched.
"""

import argparse
import json
import hashlib
import math
import pickle
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from phase2_models import POSITIONS, digest, player_state
from rate_models import (GamesConverter, RatePreprocessor, TargetTransform, build_network, evaluation_scales,
                         fit_tabular, load_dataset, partition, persistence, predict_rates, predict_raw,
                         predict_tabular, rate_metrics, rate_pair, select_converter, supervised, task_values, train,
                         tree_duration)

RATES = ("count_per_game", "yards_per_game")
VARIANTS = ("all_accepted", "excluding_numerator_disagreement")

SCRIPTS = [Path(__file__), Path(__file__).with_name("rate_models.py"), Path(__file__).with_name("phase2_models.py")]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def validate_config(config, budget, manifest):
    if config["dataset_version"] != manifest["dataset_version"] or config["games_max"] != manifest["schema"]["games_max"]:
        raise ValueError("Configuration and dataset disagree")
    if config["development_years"] != [2023, 2024] or config["seeds"] != [0, 1, 2]:
        raise ValueError("Development years and seeds must follow the frozen contract")
    if config["device"] != "cpu" or config["cpu_threads"] != 1:
        raise ValueError("This benchmark explicitly uses single-threaded CPU training")
    if config["label_variant"] != "all_accepted" or config["sensitivity_variants"] != ["excluding_numerator_disagreement"]:
        raise ValueError("Primary/sensitivity label variants are frozen")
    if config["loss"]["target_weights"] != [0.5, 0.5, 0.1] or config["loss"]["delta"] != 1.0:
        raise ValueError("Target weights and Huber delta are frozen")
    if not 1 <= config["pilot_epochs"] <= min(budget["max_pretraining_epochs"], budget["max_transfer_epochs"]):
        raise ValueError("Invalid pilot epochs")
    if config["early_stopping_patience"] < 1 or config["bootstrap_repetitions"] < 1:
        raise ValueError("Invalid patience or bootstrap repetitions")
    families = {**{k: config["tabular"][k] for k in ("ridge", "boosted_tree")},
                **{k: config["neural"][k] for k in ("mlp", "gru")}}
    for family, grid in families.items():
        if not 1 <= len(grid) <= budget["max_configurations_per_architecture"]:
            raise ValueError(f"Configuration cap violated: {family}")
    neural = config["neural"]
    if (neural["scratch_mlp_history_lengths"] != [1, 3] or neural["matrix_history_length"] != 3
            or neural["destination_context"] != [False, True] or config["tabular"]["history_lengths"] != [1, 3]
            or config["tabular"]["destination_context"] != [False, True]):
        raise ValueError("History/context ablations are frozen")
    if set(neural["pretraining"]["families"]) != {"mlp", "gru"} or set(neural["totals_control"]["families"]) != {"mlp", "gru"}:
        raise ValueError("The matched matrix and totals control cover MLP and GRU")
    if (neural["totals_control"]["history_length"] != neural["matrix_history_length"]
            or neural["totals_control"]["initialization"] != "scratch"
            or neural["totals_control"]["destination_context"] != neural["destination_context"]):
        raise ValueError("The totals control matches the scratch three-season matrix conditions")
    if not config["games_converter"]["alphas"] or len(config["games_converter"]["alphas"]) > budget["max_configurations_per_architecture"]:
        raise ValueError("Converter grid violates the configuration cap")


def steps(rows, epochs, batch_size):
    return epochs * math.ceil(len(supervised(rows)) / batch_size)


def fit_plan(config, manifest, rows, budget):
    """Every development fit with its partition and optimizer-step ceiling."""
    plan, batch = [], budget["batch_size"]
    transfer_epochs, pretraining_epochs = budget["max_transfer_epochs"], budget["max_pretraining_epochs"]
    neural = config["neural"]
    for year in config["development_years"]:
        fold = manifest["folds"][str(year)]
        part = {name: partition(rows, fold, name, year) for name in fold["partitions"] if name != "heldout"}
        transfer = [("inner", steps(part["internal_transfer_train"], transfer_epochs, batch)),
                    ("outer", steps(part["transfer_train"], transfer_epochs, batch))]
        pretraining = [(f"{boundary}_{stage}", steps(part[prefix + name], pretraining_epochs, batch))
                       for boundary, prefix in (("inner", "internal_"), ("outer", ""))
                       for stage, name in (("duration", "pretraining_duration_train"), ("refit", "pretraining"))]
        for seed in config["seeds"]:
            def add(kind, family, history, context, index, phases):
                for phase, ceiling in phases:
                    plan.append({"kind": kind, "family": family, "history": history, "context": context,
                                 "configuration_index": index, "year": year, "seed": seed, "phase": phase,
                                 "step_ceiling": ceiling})
            for index, _ in enumerate(neural["mlp"]):
                for history in neural["scratch_mlp_history_lengths"]:
                    for context in neural["destination_context"]:
                        add("rates_scratch", "mlp", history, context, index, transfer)
            for index, _ in enumerate(neural["gru"]):
                for context in neural["destination_context"]:
                    add("rates_scratch", "gru", 3, context, index, transfer)
            for family in neural["pretraining"]["families"]:
                for index, _ in enumerate(neural[family]):
                    add("pretraining", family, 3, False, index, pretraining)
                    for context in neural["destination_context"]:
                        add("rates_pretrained", family, 3, context, index, transfer)
            for family in neural["totals_control"]["families"]:
                for index, _ in enumerate(neural[family]):
                    for context in neural["totals_control"]["destination_context"]:
                        add("totals_control", family, 3, context, index, transfer)
    grid = len(config["tabular"]["history_lengths"]) * len(config["tabular"]["destination_context"]) * \
        len(config["development_years"])
    years = len(config["development_years"])
    # Converter: one fit per alpha, the inner refit at the selected alpha, and the transfer-training refit.
    return plan, {"ridge_fits": len(config["tabular"]["ridge"]) * grid + (len(config["games_converter"]["alphas"]) + 2) * years,
                  "boosted_tree_fits": 2 * len(config["tabular"]["boosted_tree"]) * len(config["seeds"]) * grid}


def time_tabular(config, rows_train):
    """Seconds for one ridge and one largest boosted-tree fit (three targets each)."""
    pre = RatePreprocessor().fit(rows_train, rows_train, 3, True)
    fit_rows = supervised(rows_train)
    x = pre.tabular(fit_rows)
    values, masks = task_values(fit_rows, "rates")
    timings = {}
    for family, make in (("ridge", lambda: Ridge(**config["tabular"]["ridge"][0])),
                         ("boosted_tree", lambda: HistGradientBoostingRegressor(
                             **config["tabular"]["boosted_tree"][-1], max_iter=config["tabular"]["tree_max_iterations"],
                             early_stopping=False, random_state=0))):
        started = time.perf_counter()
        for j in range(3):
            make().fit(x[masks[:, j]], values[masks[:, j], j])
        timings[family] = time.perf_counter() - started
    return timings


def run_pilot(args):
    config = json.loads(args.config.read_text())
    budget = json.loads(Path(config["budget_contract"]).read_text())["compute_budget"]
    manifest, rows = load_dataset(config["dataset_dir"], config["dataset_version"])
    validate_config(config, budget, manifest)
    prior = json.loads(Path(config["prior_run"]).read_text())
    consumed, pilot_hours = prior["cumulative_development_hours"], prior["cumulative_pilot_hours"]
    previous = None
    if args.prior_pilot is not None:  # an earlier pilot on this contract already spent pilot compute
        previous = json.loads(args.prior_pilot.read_text())
        if (previous["prior_run_sha256"] != digest(config["prior_run"]) or previous["test_2025_evaluated"]
                or previous["cumulative_pilot_hours"] < pilot_hours):
            raise ValueError("Prior pilot must follow the same prior run without 2025 evaluation")
        pilot_hours = previous["cumulative_pilot_hours"]
    if not 0 <= consumed < budget["development_device_hours"] or not 0 <= pilot_hours < budget["pilot_device_hours"]:
        raise RuntimeError("No development or pilot compute remains")
    if args.output_dir.exists():
        raise FileExistsError(f"Use a new output directory to preserve previous runs: {args.output_dir}")
    torch.set_num_threads(config["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    deadline = started + (budget["pilot_device_hours"] - pilot_hours) * 3600

    plan, tabular_counts = fit_plan(config, manifest, rows, budget)
    year = max(config["development_years"])
    fold = manifest["folds"][str(year)]
    part = {name: partition(rows, fold, name, year) for name in ("internal_transfer_train", "internal_transfer_validation", "internal_pretraining",
                         "internal_pretraining_duration_train", "internal_pretraining_duration_validation",
                         "transfer_train")}
    weights, epochs = config["loss"]["target_weights"], config["pilot_epochs"]
    settings = {f: config["neural"][f][-1] for f in ("mlp", "gru")}
    inner_scales = evaluation_scales(part["internal_transfer_train"])
    frozen = fold["internal_evaluation_rate_scales_ddof0"][config["label_variant"]]
    if not np.allclose(inner_scales, [[frozen[p][t] for t in ("count_per_game", "yards_per_game")] for p in POSITIONS],
                       rtol=1e-12, atol=0):
        raise ValueError("Recomputed evaluation scales disagree with the frozen manifest")
    duration_scales = evaluation_scales(part["internal_pretraining_duration_train"])
    measurements = []
    for family in ("mlp", "gru"):
        for kind, context, mode in (("rates_scratch", False, "rates"), ("rates_scratch", True, "rates"),
                                    ("totals_control", True, "totals"), ("pretraining", False, "rates")):
            if kind == "pretraining":
                training, validation = part["internal_pretraining_duration_train"], part["internal_pretraining_duration_validation"]
                pre = RatePreprocessor().fit(training, [], 3, False)
                scales, transfer_rows = duration_scales, training
            else:
                training, validation = part["internal_transfer_train"], part["internal_transfer_validation"]
                pre = RatePreprocessor().fit(part["internal_pretraining"], training, 3, context)
                scales, transfer_rows = inner_scales, part["internal_pretraining"]
            transform = TargetTransform().fit(transfer_rows, mode, config["games_max"])
            games = None
            if mode == "totals":  # timing only: first converter alpha, no selection and no error read
                games = GamesConverter().fit(training, config["games_converter"]["alphas"][0],
                                             config["games_max"]).predict(validation)
            _, log = train(settings[family], pre, transform, training, 0, epochs, budget, weights, family,
                           validation, scales, epochs + 1, deadline, validation_games=games)
            measurements.append({"kind": kind, "family": family, "context": context, "mode": mode,
                                 "settings": settings[family], "parameters": log["parameters"],
                                 "epochs": log["epochs"], "optimizer_steps": log["optimizer_steps"],
                                 "supervised_rows": log["supervised_rows"], "seconds": log["seconds"],
                                 "seconds_per_step": log["seconds"] / log["optimizer_steps"]})
    tabular_seconds = time_tabular(config, part["transfer_train"])

    timed = {(m["kind"], m["family"], m["context"]): m["seconds_per_step"] for m in measurements}

    def rate(entry):
        """Pretrained fine-tuning costs as scratch; totals use the timed destination-aware control."""
        if entry["kind"] in ("rates_scratch", "rates_pretrained"):
            return timed[("rates_scratch", entry["family"], entry["context"])]
        return timed[(entry["kind"], entry["family"], entry["kind"] == "totals_control")]

    neural_seconds = sum(entry["step_ceiling"] * rate(entry) for entry in plan)
    tabular_total = tabular_counts["ridge_fits"] * tabular_seconds["ridge"] + \
        tabular_counts["boosted_tree_fits"] * tabular_seconds["boosted_tree"]
    estimate = 2 * (neural_seconds + tabular_total) / 3600
    remaining = budget["development_device_hours"] - consumed
    elapsed = time.perf_counter() - started
    summary = {}
    for entry in plan:
        key = f"{entry['kind']}|{entry['family']}"
        summary.setdefault(key, {"fits": 0, "step_ceiling": 0})
        summary[key]["fits"] += 1
        summary[key]["step_ceiling"] += entry["step_ceiling"]
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(), "dataset_version": manifest["dataset_version"],
        "dataset_manifest_sha256": digest(Path(config["dataset_dir"]) / "manifest.json"),
        "flat_sha256": manifest["outputs"]["flat.jsonl"]["sha256"],
        "config": config, "config_sha256": digest(args.config),
        "budget_contract_sha256": digest(config["budget_contract"]), "prior_run_sha256": digest(config["prior_run"]),
        "prior_pilot_sha256": digest(args.prior_pilot) if previous else None,
        "scripts": {str(p): digest(p) for p in SCRIPTS},
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__},
        "hardware": {"platform": platform.platform(), "device": "cpu", "threads": torch.get_num_threads()},
        "pilot_fold": year, "pilot_partitions": "internal 2024 fold only; validation predictions timed, never scored or saved",
        "measurements": measurements, "tabular_seconds_per_fit": tabular_seconds,
        "tabular_note": "ridge fits include converter selection/refits; boosted trees include inner duration fits",
        "plan": {"neural_fits": len(plan), "by_kind": summary, **tabular_counts,
                 "neural_step_ceiling": sum(e["step_ceiling"] for e in plan)},
        "estimated_development_hours_with_2x_margin": estimate,
        "prior_development_hours": consumed, "cumulative_development_hours": consumed,
        "remaining_development_hours": remaining, "prior_cumulative_pilot_hours": pilot_hours,
        "fits_remaining_budget": estimate <= remaining,
        "excluded_from_estimate": "R4 athlete-purged refits, GRU order diagnostic and bootstrap intervals; estimate them before R4",
        "elapsed_seconds": elapsed, "cumulative_pilot_hours": pilot_hours + elapsed / 3600,
        "test_2025_evaluated": False}
    if report["cumulative_pilot_hours"] > budget["pilot_device_hours"]:
        raise RuntimeError("Pilot exceeded its compute ceiling")
    args.output_dir.mkdir(parents=True)
    write_json(args.output_dir / "pilot.json", report)
    print(f"Rate pilot: {len(plan)} neural fits, development ceiling {estimate:.3f} CPU hours with 2x margin; "
          f"{remaining:.3f} remain", flush=True)
    if not report["fits_remaining_budget"]:
        raise RuntimeError("Pilot estimate exceeds the remaining development budget")


def variant_name(family, history, context):
    return f"{family}_h{history}_{'destination' if context else 'player'}"


KIND_SUFFIX = {"rates_scratch": "", "rates_pretrained": "_pretrained", "totals_control": "_totals"}


def scale_array(frozen):
    return np.array([[frozen[p][t] for t in RATES] for p in POSITIONS])


def fold_data(manifest, rows, year, minimum):
    """Frozen partitions, nested boundaries, evaluation scales and held-out cohorts for one development fold."""
    fold = manifest["folds"][str(year)]
    part = {"transfer_train": partition(rows, fold, "transfer_train", year),
            "heldout": partition(rows, fold, "heldout", year + 1),
            "internal_transfer_train": partition(rows, fold, "internal_transfer_train", year - 1),
            "internal_transfer_validation": partition(rows, fold, "internal_transfer_validation", year)}
    for name, season in (("heldout", year), ("internal_transfer_validation", year - 1)):
        if any(r["outcome_year"] != season for r in part[name]):
            raise ValueError(f"{name} must be the {season} season")
    if any(r["cohort"] != "transfer" for rows_ in part.values() for r in rows_):
        raise ValueError("Transfer partitions accept only transfer outcomes")
    for prefix, boundary in (("", year), ("internal_", year - 1)):
        corpus = partition(rows, fold, prefix + "pretraining", boundary)
        training = partition(rows, fold, prefix + "pretraining_duration_train", boundary - 1)
        validation = partition(rows, fold, prefix + "pretraining_duration_validation", boundary)
        ids = [{r["example_id"] for r in x} for x in (training, validation, corpus)]
        if (any(r["outcome_year"] != boundary - 1 for r in validation) or ids[0] & ids[1] or ids[0] | ids[1] != ids[2]
                or any(r["cohort"] != "same_school" for r in corpus)):
            raise ValueError("Pretraining partitions must be same-school and disjointly cover the permitted corpus")
        part.update({prefix + "pretraining": corpus, prefix + "pretraining_duration_train": training,
                     prefix + "pretraining_duration_validation": validation})
    scales = {}
    for variant in VARIANTS:
        scales[variant] = {}
        for key, name, frozen in (("outer", "transfer_train", "evaluation_rate_scales_ddof0"),
                                  ("inner", "internal_transfer_train", "internal_evaluation_rate_scales_ddof0")):
            recomputed = evaluation_scales(part[name], minimum, variant)
            if not np.allclose(recomputed, scale_array(fold[frozen][variant]), rtol=1e-12, atol=0):
                raise ValueError(f"{year} {key} {variant} scales disagree with the frozen manifest")
            scales[variant][key] = recomputed
        cohort = fold["cohorts"][variant]["heldout"]
        if [r["example_id"] for r in part["heldout"] if rate_pair(r, variant)] != cohort["rate_pairs"]:
            raise ValueError(f"{year} {variant} held-out rate-pair cohort differs from the frozen manifest")
    if [r["example_id"] for r in part["heldout"] if r["target_mask"][2]] != fold["cohorts"]["all_accepted"]["heldout"]["games_labels"]:
        raise ValueError(f"{year} held-out GP cohort differs from the frozen manifest")
    return {"part": part, "scales": scales}


def score(rows, rates, games, scales):
    """Primary rate score and raw errors, flagged-numerator sensitivity, and raw-games GP error on observed GP."""
    result = rate_metrics(rows, rates, games, scales["all_accepted"]["outer"])
    result["sensitivity"] = {VARIANTS[1]: rate_metrics(rows, rates, games, scales[VARIANTS[1]]["outer"], VARIANTS[1])}
    observed = np.array([r["target_mask"][2] for r in rows])
    truth = np.array([r["targets"][2] if r["target_mask"][2] else 0.0 for r in rows])
    result["games_played"] = {"n": int(observed.sum()), "mae": float(np.abs(games - truth)[observed].mean())}
    return result


def coverage(rows):
    report = {}
    for position in POSITIONS:
        selected = [r for r in rows if r["position"] == position]
        report[position] = {"rows": len(selected), "games_labels": sum(r["target_mask"][2] for r in selected),
                            "verified_zero_games": sum(r["target_mask"][2] and r["targets"][2] == 0 for r in selected),
                            "rate_pairs": sum(rate_pair(r) for r in selected),
                            "rate_pairs_excluding_numerator_disagreement": sum(rate_pair(r, VARIANTS[1]) for r in selected)}
    return report


def corpus_summary(rows, heldout):
    held = {r["player_id"] for r in heldout}
    return {"rows": len(rows), "supervised_rows": len(supervised(rows)),
            "athletes": len({r["player_id"] for r in rows}),
            "observed_labels": {t: int(sum(r["target_mask"][j] for r in rows))
                                for j, t in enumerate((*RATES, "games_played"))},
            "outcome_years": sorted({r["outcome_year"] for r in rows}),
            "example_ids_sha256": hashlib.sha256(json.dumps([r["example_id"] for r in rows]).encode()).hexdigest(),
            "heldout_overlap_athletes": len(held & {r["player_id"] for r in rows})}


def neural_transforms(ctx, year, internal, history, context, mode):
    """History/target moments on the permitted same-school corpus; destination moments on transfer training."""
    key = ("neural", year, internal, history, context, mode)
    if key not in ctx["transforms"]:
        part, prefix = ctx["folds"][year]["part"], "internal_" if internal else ""
        corpus = part[prefix + "pretraining"]
        ctx["transforms"][key] = (RatePreprocessor().fit(corpus, part[prefix + "transfer_train"], history, context),
                                  TargetTransform().fit(corpus, mode, ctx["config"]["games_max"]))
    return ctx["transforms"][key]


def tabular_transforms(ctx, year, internal, history, context):
    """All tabular moments on transfer training."""
    key = ("tabular", year, internal, history, context)
    if key not in ctx["transforms"]:
        training = ctx["folds"][year]["part"][("internal_" if internal else "") + "transfer_train"]
        ctx["transforms"][key] = (RatePreprocessor().fit(training, training, history, context),
                                  TargetTransform().fit(training, "rates", ctx["config"]["games_max"]))
    return ctx["transforms"][key]


def converters(ctx, year):
    """Shared GP converter: alpha by internal-validation GP MAE, refit on transfer training.

    The inner converter (selected alpha on internal transfer training) converts totals-control forecasts
    for internal duration selection."""
    config, fold = ctx["config"], ctx["folds"][year]
    part, alphas, games_max = fold["part"], config["games_converter"]["alphas"], config["games_max"]
    converter, selection = select_converter(part["internal_transfer_train"], part["internal_transfer_validation"],
                                            part["transfer_train"], alphas, games_max)
    inner = GamesConverter().fit(part["internal_transfer_train"], selection["selected"]["alpha"], games_max)
    report = {**selection, "fit_rows": converter.fit_rows, "inner_fit_rows": inner.fit_rows}
    for name, model, rows in (("heldout", converter, part["heldout"]),
                              ("internal_validation", inner, part["internal_transfer_validation"])):
        raw = np.exp(model.model.predict(model.pre.tabular(rows)))
        games = model.predict(rows)
        observed = [i for i, r in enumerate(rows) if r["target_mask"][2]]
        report[name] = {"rows": len(rows), "clipped_at_1": float(np.mean(raw <= 1)),
                        "clipped_at_games_max": float(np.mean(raw >= games_max)),
                        "games_mae": float(np.mean([abs(games[i] - rows[i]["targets"][2]) for i in observed])),
                        "games_labels": len(observed)}
        fold[f"converter_{name}"] = games
    return report


def save_predictions(stream, variant, index, seed, year, rows, rates, games, totals=None, converter_games=None):
    for i, row in enumerate(rows):
        record = {"variant": variant, "configuration_index": index, "seed": seed, "year": year,
                  "example_id": row["example_id"], "player_id": row["player_id"], "position": row["position"],
                  "rates": rates[i].tolist(), "games": float(games[i])}
        if totals is not None:
            record.update(totals=totals[i].tolist(), converter_games=float(converter_games[i]))
        stream.write(json.dumps(record, allow_nan=False) + "\n")
    stream.flush()


def tabular_fit(ctx, family, history, context, index, settings, year, seed):
    config, fold = ctx["config"], ctx["folds"][year]
    part = fold["part"]
    inner_pre, inner_transform = tabular_transforms(ctx, year, True, history, context)
    pre, transform = tabular_transforms(ctx, year, False, history, context)
    inner_log, duration = None, None
    if family == "boosted_tree":
        inner = fit_tabular(family, settings, inner_pre, inner_transform, part["internal_transfer_train"], seed,
                            config["tabular"]["tree_max_iterations"])
        duration, curve = tree_duration(inner, inner_pre, inner_transform, part["internal_transfer_validation"],
                                        fold["scales"]["all_accepted"]["inner"])
        inner_log = {"best_iteration": duration, "curve": curve}
    models = fit_tabular(family, settings, pre, transform, part["transfer_train"], seed, duration)
    rates, games = predict_tabular(models, pre, transform, part["heldout"])
    variant = variant_name(family, history, context)
    path = ctx["checkpoints"] / f"{variant}_c{index}_{year}_s{seed}.pkl"
    with path.open("wb") as stream:
        pickle.dump({"models": models, "settings": settings, "duration": duration}, stream)
    save_predictions(ctx["stream"], variant, index, seed, year, part["heldout"], rates, games)
    return {"variant": variant, "kind": family, "family": family, "history": history, "context": context,
            "configuration_index": index, "settings": settings, "year": year, "seed": seed,
            "seed_invariant": family == "ridge", "duration": duration, "inner_training": inner_log,
            "metrics": score(part["heldout"], rates, games, fold["scales"]),
            "checkpoint": str(path), "checkpoint_sha256": digest(path)}


def pretrain(ctx, family, index, settings, year, internal, seed):
    """Fresh player-only same-school encoder: duration on the last permitted season, refit on the full corpus."""
    config, budget = ctx["config"], ctx["budget"]
    part, prefix = ctx["folds"][year]["part"], "internal_" if internal else ""
    training, validation = part[prefix + "pretraining_duration_train"], part[prefix + "pretraining_duration_validation"]
    corpus, weights, delta = part[prefix + "pretraining"], config["loss"]["target_weights"], config["loss"]["delta"]
    selector_pre = RatePreprocessor().fit(training, [], 3, False)
    selector_transform = TargetTransform().fit(training, "rates", config["games_max"])
    scales = evaluation_scales(training, ctx["minimum"])
    _, selector_log = train(settings, selector_pre, selector_transform, training, seed, budget["max_pretraining_epochs"],
                            budget, weights, family, validation, scales, config["early_stopping_patience"],
                            ctx["deadline"], delta=delta)
    duration = selector_log["best_epoch"]
    pre, transform = neural_transforms(ctx, year, internal, 3, False, "rates")
    model, refit_log = train(settings, pre, transform, corpus, seed, duration, budget, weights, family,
                             deadline=ctx["deadline"], delta=delta)
    name = f"{family}_c{index}_{year}_{'internal' if internal else 'outer'}_s{seed}"
    path = ctx["pretraining_dir"] / f"{name}.pt"
    torch.save({"state_dict": model.state_dict(), "settings": settings, "family": family, "duration": duration,
                "preprocessing": pre.metadata(), "targets": transform.metadata()}, path)
    heldout = part["heldout"]
    return player_state(model), {
        "family": family, "configuration_index": index, "settings": settings, "year": year, "internal": internal,
        "seed": seed, "boundary_exclusive": year - int(internal), "duration": duration,
        "selector_training": selector_log, "refit_training": refit_log, "selector_rate_scales_ddof0": scales.tolist(),
        "duration_train": corpus_summary(training, heldout), "duration_validation": corpus_summary(validation, heldout),
        "corpus": corpus_summary(corpus, heldout), "checkpoint": str(path), "checkpoint_sha256": digest(path)}


def neural_fit(ctx, kind, family, history, context, index, settings, year, seed, sources=None):
    """Inner fit with rate-score early stopping, refit on transfer training at that duration, held-out forecast."""
    config, budget, fold = ctx["config"], ctx["budget"], ctx["folds"][year]
    part, weights, delta = fold["part"], config["loss"]["target_weights"], config["loss"]["delta"]
    mode = "totals" if kind == "totals_control" else "rates"
    inner_pre, inner_transform = neural_transforms(ctx, year, True, history, context, mode)
    pre, transform = neural_transforms(ctx, year, False, history, context, mode)
    inner_games = fold["converter_internal_validation"] if mode == "totals" else None
    heldout_games = fold["converter_heldout"] if mode == "totals" else None
    inner_state, outer_state = (sources["inner"][0], sources["outer"][0]) if sources else (None, None)
    _, inner_log = train(settings, inner_pre, inner_transform, part["internal_transfer_train"], seed,
                         budget["max_transfer_epochs"], budget, weights, family, part["internal_transfer_validation"],
                         fold["scales"]["all_accepted"]["inner"], config["early_stopping_patience"], ctx["deadline"],
                         inner_state, delta, inner_games)
    duration = inner_log["best_epoch"]
    model, outer_log = train(settings, pre, transform, part["transfer_train"], seed, duration, budget, weights, family,
                             deadline=ctx["deadline"], initial_player_state=outer_state, delta=delta)
    heldout = part["heldout"]
    rates, games = predict_rates(model, pre, transform, heldout, heldout_games)
    variant = variant_name(family + KIND_SUFFIX[kind], history, context)
    path = ctx["checkpoints"] / f"{variant}_c{index}_{year}_s{seed}.pt"
    torch.save({"state_dict": model.state_dict(), "settings": settings, "family": family, "kind": kind,
                "history": history, "context": context, "duration": duration,
                "preprocessing": pre.metadata(), "targets": transform.metadata()}, path)
    totals = predict_raw(model, pre, transform, heldout)[:, :2] if mode == "totals" else None
    save_predictions(ctx["stream"], variant, index, seed, year, heldout, rates, games, totals, heldout_games)
    log = {"variant": variant, "kind": kind, "family": family, "history": history, "context": context,
           "configuration_index": index, "settings": settings, "year": year, "seed": seed, "seed_invariant": False,
           "duration": duration, "inner_training": inner_log, "outer_training": outer_log,
           "metrics": score(heldout, rates, games, fold["scales"]),
           "checkpoint": str(path), "checkpoint_sha256": digest(path)}
    if sources:
        log.update(inner_pretraining_checkpoint_sha256=sources["inner"][1]["checkpoint_sha256"],
                   pretraining_checkpoint_sha256=sources["outer"][1]["checkpoint_sha256"])
    return log


def provenance(config_path, config, manifest):
    return {"dataset_version": manifest["dataset_version"],
            "dataset_manifest_sha256": digest(Path(config["dataset_dir"]) / "manifest.json"),
            "flat_sha256": manifest["outputs"]["flat.jsonl"]["sha256"], "config_sha256": digest(config_path),
            "budget_contract_sha256": digest(config["budget_contract"]), "prior_run_sha256": digest(config["prior_run"]),
            "scripts": {str(p): digest(p) for p in SCRIPTS}}


def mean_by_position(fits):
    """Seed-mean raw MAE/RMSE per position and rate target, plus seed-mean GP MAE."""
    result = {}
    for position in POSITIONS:
        entries = [f["metrics"]["by_position"][position] for f in fits]
        result[position] = {"rate_pairs": entries[0]["rate_pairs"],
                            **{t: {m: float(np.mean([e[t][m] for e in entries])) for m in ("mae", "rmse")} for t in RATES},
                            "games_played": {"n": entries[0]["games_played"]["n"], "mae": float(np.mean(
                                [e["games_played"]["mae"] for e in entries])) if entries[0]["games_played"]["n"] else None}}
    return result


def select(fits, config):
    """Per variant, candidate S = mean(S_2023, S_2024) of seed-mean rate scores; ties keep candidate order."""
    groups = {}
    for fit in fits:
        groups.setdefault(fit["variant"], {}).setdefault(fit["configuration_index"], []).append(fit)
    selected = {}
    for variant, by_index in groups.items():
        candidates = []
        for index in sorted(by_index):
            by_year = {}
            for year in config["development_years"]:
                chosen = sorted((f for f in by_index[index] if f["year"] == year), key=lambda f: f["seed"])
                expected = [0] if chosen and chosen[0]["seed_invariant"] else config["seeds"]
                if [f["seed"] for f in chosen] != expected:
                    raise ValueError(f"{variant} c{index} {year}: incomplete seeds")
                scores = [f["metrics"]["primary_rate_score"] for f in chosen]
                by_year[str(year)] = {
                    "mean_score": float(np.mean(scores)), "seed_score_std_ddof0": float(np.std(scores)),
                    "seed_scores": scores,
                    "sensitivity_mean_score": float(np.mean([f["metrics"]["sensitivity"][VARIANTS[1]]["primary_rate_score"]
                                                             for f in chosen])),
                    "games_mae": float(np.mean([f["metrics"]["games_played"]["mae"] for f in chosen])),
                    "durations": [f["duration"] for f in chosen], "by_position": mean_by_position(chosen)}
            candidates.append({"configuration_index": index, "settings": by_index[index][0]["settings"],
                               "by_year": by_year,
                               "selection_score": float(np.mean([v["mean_score"] for v in by_year.values()])),
                               "sensitivity_selection_score": float(np.mean(
                                   [v["sensitivity_mean_score"] for v in by_year.values()]))})
        selected[variant] = {**min(candidates, key=lambda c: c["selection_score"]), "candidates": candidates}
    return selected


def differences(selected, config):
    """Point differences (model minus reference) of selected S and per-year seed-mean scores. No intervals (R4)."""
    def diff(model, reference, a=None, b=None):
        a, b = a or selected[model], b or selected[reference]
        return {"model": model, "reference": reference, "selection_score": a["selection_score"] - b["selection_score"],
                "by_year": {y: a["by_year"][y]["mean_score"] - b["by_year"][y]["mean_score"] for y in a["by_year"]}}
    result = {}

    def add(model, reference):
        result[f"{model}_minus_{reference}"] = diff(model, reference)
    for family in ("ridge", "boosted_tree", "mlp"):
        for history in (1, 3):
            add(variant_name(family, history, True), variant_name(family, history, False))
        for context in (False, True):
            add(variant_name(family, 3, context), variant_name(family, 1, context))
    for context in (False, True):
        for family in ("mlp", "gru"):
            add(variant_name(family + "_pretrained", 3, context), variant_name(family, 3, context))
            add(variant_name(family, 3, context), variant_name(family + "_totals", 3, context))
        for suffix in ("", "_pretrained", "_totals"):
            add(variant_name("gru" + suffix, 3, context), variant_name("mlp" + suffix, 3, context))
    for family in ("gru", "mlp_pretrained", "gru_pretrained", "mlp_totals", "gru_totals"):
        add(variant_name(family, 3, True), variant_name(family, 3, False))
    for variant in selected:
        if variant != "persistence":
            add(variant, "persistence")
    matched = {}
    for family in ("mlp", "gru"):
        for context in (False, True):
            scratch, pretrained = variant_name(family, 3, context), variant_name(family + "_pretrained", 3, context)
            for a, b in zip(selected[pretrained]["candidates"], selected[scratch]["candidates"]):
                matched[f"{pretrained}_minus_{scratch}_c{a['configuration_index']}"] = diff(pretrained, scratch, a, b)
    return result, matched


def run_development(args):
    config = json.loads(args.config.read_text())
    budget = json.loads(Path(config["budget_contract"]).read_text())["compute_budget"]
    manifest, rows = load_dataset(config["dataset_dir"], config["dataset_version"])
    validate_config(config, budget, manifest)
    pilot = json.loads(args.pilot.read_text())
    prior = json.loads(Path(config["prior_run"]).read_text())
    consumed = prior["cumulative_development_hours"]
    current = provenance(args.config, config, manifest)
    if args.prior_failed_run is not None:  # a failed R3 attempt already spent development compute
        failed = json.loads(args.prior_failed_run.read_text())
        if (failed["status"] != "failed" or failed["prior_run_sha256"] != current["prior_run_sha256"]
                or failed["flat_sha256"] != current["flat_sha256"] or failed["cumulative_development_hours"] < consumed):
            raise ValueError("Prior failed run must follow the same prior run and dataset")
        consumed = failed["cumulative_development_hours"]
    if any(pilot[key] != value for key, value in current.items()) or pilot["test_2025_evaluated"]:
        raise ValueError("Rerun the pilot with the current implementation, configuration, data and prior run")
    remaining = budget["development_device_hours"] - consumed
    if not 0 < remaining or pilot["estimated_development_hours_with_2x_margin"] > remaining:
        raise RuntimeError("Pilot estimate exceeds the remaining development budget")
    if args.output_dir.exists():
        raise FileExistsError(f"Use a new output directory to preserve previous runs: {args.output_dir}")
    torch.set_num_threads(config["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    minimum = manifest["config"]["scale_min_training_rate_pairs"]
    ctx = {"config": config, "budget": budget, "minimum": minimum, "transforms": {},
           "deadline": started + remaining * 3600,
           "folds": {year: fold_data(manifest, rows, year, minimum) for year in config["development_years"]},
           "checkpoints": args.output_dir / "checkpoints", "pretraining_dir": args.output_dir / "pretraining"}
    ctx["checkpoints"].mkdir(parents=True)
    ctx["pretraining_dir"].mkdir()
    result = {"created_at": datetime.now(timezone.utc).isoformat(), **current, "config": config,
              "pilot_sha256": digest(args.pilot),
              "prior_failed_run_sha256": digest(args.prior_failed_run) if args.prior_failed_run else None,
              "versions": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__},
              "hardware": {"platform": platform.platform(), "device": "cpu", "threads": torch.get_num_threads()},
              "status": "running", "prior_development_hours": consumed,
              "cumulative_pilot_hours": pilot["cumulative_pilot_hours"], "coverage": {}, "converters": {},
              "persistence_medians": {}, "fits": [], "pretraining": [], "compute_seconds": {}, "test_2025_evaluated": False}

    def checkpoint_run():
        result["elapsed_seconds"] = time.perf_counter() - started
        result["development_device_hours"] = result["elapsed_seconds"] / 3600
        result["cumulative_development_hours"] = consumed + result["development_device_hours"]
        write_json(args.output_dir / "run.json", result)
        if result["cumulative_development_hours"] > budget["development_device_hours"]:
            raise RuntimeError("Development compute budget exhausted")

    def timed(kind, function, *arguments, **keywords):
        began = time.perf_counter()
        output = function(*arguments, **keywords)
        result["compute_seconds"][kind] = result["compute_seconds"].get(kind, 0.0) + time.perf_counter() - began
        return output

    def log(fit):
        result["fits"].append(fit)
        print(f"{fit['variant']} c{fit['configuration_index']} {fit['year']} s{fit['seed']}: "
              f"S={fit['metrics']['primary_rate_score']:.4f} duration={fit['duration']}", flush=True)

    try:
        development_fits(ctx, result, timed, log, checkpoint_run)
    except BaseException:
        result["status"] = "failed"  # record spent compute; a retry must chain with --prior-failed-run
        result["elapsed_seconds"] = time.perf_counter() - started
        result["development_device_hours"] = result["elapsed_seconds"] / 3600
        result["cumulative_development_hours"] = consumed + result["development_device_hours"]
        write_json(args.output_dir / "run.json", result)
        raise
    result["selected"] = select(result["fits"], config)
    result["differences"], result["matched_configuration_differences"] = differences(result["selected"], config)
    result["predictions_sha256"] = digest(args.output_dir / "predictions.jsonl")
    result["status"] = "complete"
    checkpoint_run()
    write_summary(args.output_dir / "summary.md", result)
    print(f"R3 development complete: {result['development_device_hours']:.3f} CPU hours; "
          f"cumulative {result['cumulative_development_hours']:.3f}", flush=True)


def development_fits(ctx, result, timed, log, checkpoint_run):
    """Every R3 fit in a fixed order; predictions stream to predictions.jsonl."""
    config = ctx["config"]
    neural, tabular = config["neural"], config["tabular"]
    with (ctx["checkpoints"].parent / "predictions.jsonl").open("w") as ctx["stream"]:
        for year in config["development_years"]:
            part = ctx["folds"][year]["part"]
            result["coverage"][str(year)] = {"heldout": coverage(part["heldout"]),
                                             "transfer_train": coverage(part["transfer_train"])}
            result["converters"][str(year)] = timed("converter", converters, ctx, year)
            rates, games, medians = persistence(part["transfer_train"], part["heldout"])
            result["persistence_medians"][str(year)] = medians
            save_predictions(ctx["stream"], "persistence", 0, 0, year, part["heldout"], rates, games)
            log({"variant": "persistence", "kind": "persistence", "configuration_index": 0, "settings": None,
                 "year": year, "seed": 0, "seed_invariant": True, "duration": None,
                 "metrics": score(part["heldout"], rates, games, ctx["folds"][year]["scales"])})
        for family in ("ridge", "boosted_tree"):
            for history in tabular["history_lengths"]:
                for context in tabular["destination_context"]:
                    for index, settings in enumerate(tabular[family]):
                        for year in config["development_years"]:
                            for seed in ([0] if family == "ridge" else config["seeds"]):
                                log(timed(family, tabular_fit, ctx, family, history, context, index, settings, year, seed))
                    checkpoint_run()
        for family, histories in (("mlp", neural["scratch_mlp_history_lengths"]), ("gru", [neural["matrix_history_length"]])):
            for history in histories:
                for context in neural["destination_context"]:
                    for index, settings in enumerate(neural[family]):
                        for year in config["development_years"]:
                            for seed in config["seeds"]:
                                log(timed("rates_scratch", neural_fit, ctx, "rates_scratch", family, history, context,
                                          index, settings, year, seed))
                        checkpoint_run()
        for family in neural["pretraining"]["families"]:
            for index, settings in enumerate(neural[family]):
                for year in config["development_years"]:
                    for seed in config["seeds"]:
                        sources = {}
                        for stage in ("inner", "outer"):
                            state, report = timed("pretraining", pretrain, ctx, family, index, settings, year,
                                                  stage == "inner", seed)
                            result["pretraining"].append(report)
                            sources[stage] = (state, report)
                        for context in neural["destination_context"]:
                            log(timed("rates_pretrained", neural_fit, ctx, "rates_pretrained", family,
                                      neural["matrix_history_length"], context, index, settings, year, seed, sources))
                    checkpoint_run()
        for family in neural["totals_control"]["families"]:
            for context in neural["totals_control"]["destination_context"]:
                for index, settings in enumerate(neural[family]):
                    for year in config["development_years"]:
                        for seed in config["seeds"]:
                            log(timed("totals_control", neural_fit, ctx, "totals_control", family,
                                      neural["totals_control"]["history_length"], context, index, settings, year, seed))
                    checkpoint_run()


def run_verify(args):
    """Reload every checkpoint, refit deterministic transforms and reproduce predictions, masks and scores."""
    run_path = args.output_dir / "run.json"
    run = json.loads(run_path.read_text())
    config = run["config"]
    manifest, rows = load_dataset(config["dataset_dir"], config["dataset_version"])
    current = provenance(args.config, config, manifest)
    if (run["status"] != "complete" or any(run[key] != value for key, value in current.items())
            or json.loads(args.config.read_text()) != config
            or run["predictions_sha256"] != digest(args.output_dir / "predictions.jsonl") or run["test_2025_evaluated"]):
        raise ValueError("Run is incomplete, or its implementation, configuration, data or predictions changed")
    torch.set_num_threads(config["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    minimum = manifest["config"]["scale_min_training_rate_pairs"]
    ctx = {"config": config, "minimum": minimum, "transforms": {},
           "folds": {year: fold_data(manifest, rows, year, minimum) for year in config["development_years"]}}
    for year in config["development_years"]:
        report = converters(ctx, year)
        if report != run["converters"][str(year)]:
            raise ValueError(f"{year}: converter selection or forecasts differ")
    groups = {}
    for line in (args.output_dir / "predictions.jsonl").read_text().splitlines():
        record = json.loads(line)
        groups.setdefault(tuple(record[k] for k in ("variant", "configuration_index", "year", "seed")), []).append(record)
    if len(groups) != len(run["fits"]):
        raise ValueError("Prediction groups and fits differ")
    for fit in run["fits"]:
        year, fold = fit["year"], ctx["folds"][fit["year"]]
        heldout = fold["part"]["heldout"]
        records = groups[(fit["variant"], fit["configuration_index"], year, fit["seed"])]
        if [r["example_id"] for r in records] != [r["example_id"] for r in heldout]:
            raise ValueError(f"{fit['variant']}: predictions differ from frozen held-out rows/order")
        if fit["kind"] != "persistence" and digest(fit["checkpoint"]) != fit["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint changed: {fit['checkpoint']}")
        totals = None
        if fit["kind"] == "persistence":
            rates, games, _ = persistence(fold["part"]["transfer_train"], heldout)
        elif fit["kind"] in ("ridge", "boosted_tree"):
            with open(fit["checkpoint"], "rb") as stream:
                saved = pickle.load(stream)
            pre, transform = tabular_transforms(ctx, year, False, fit["history"], fit["context"])
            rates, games = predict_tabular(saved["models"], pre, transform, heldout)
        else:
            saved = torch.load(fit["checkpoint"], weights_only=True)
            mode = "totals" if fit["kind"] == "totals_control" else "rates"
            pre, transform = neural_transforms(ctx, year, False, fit["history"], fit["context"], mode)
            if saved["preprocessing"] != pre.metadata() or saved["targets"] != transform.metadata():
                raise ValueError(f"{fit['checkpoint']}: transforms differ from a deterministic refit")
            model = build_network(saved["settings"], pre.features(heldout[:1]), saved["family"])
            model.load_state_dict(saved["state_dict"])
            converter = fold["converter_heldout"] if mode == "totals" else None
            rates, games = predict_rates(model, pre, transform, heldout, converter)
            if mode == "totals":
                totals = predict_raw(model, pre, transform, heldout)[:, :2]
                if not np.array_equal(converter, [r["converter_games"] for r in records]):
                    raise ValueError(f"{fit['checkpoint']}: converter forecasts differ")
        if (not np.array_equal(rates, [r["rates"] for r in records]) or not np.array_equal(games, [r["games"] for r in records])
                or (totals is not None and not np.array_equal(totals, [r["totals"] for r in records]))):
            raise ValueError(f"{fit['variant']} c{fit['configuration_index']} {year} s{fit['seed']}: predictions differ")
        if score(heldout, rates, games, fold["scales"]) != fit["metrics"]:
            raise ValueError(f"{fit['variant']} c{fit['configuration_index']} {year} s{fit['seed']}: scores differ")
    for report in run["pretraining"]:
        if digest(report["checkpoint"]) != report["checkpoint_sha256"]:
            raise ValueError(f"Pretraining checkpoint changed: {report['checkpoint']}")
    selected = select(run["fits"], config)
    if (json.loads(json.dumps(selected)) != run["selected"] or
            json.loads(json.dumps(differences(selected, config))) != [run["differences"], run["matched_configuration_differences"]]):
        raise ValueError("Selection or differences differ from the recorded run")
    verification = {"created_at": datetime.now(timezone.utc).isoformat(), "run_sha256": digest(run_path),
                    "scripts": {str(p): digest(p) for p in SCRIPTS}, "fits_verified": len(run["fits"]),
                    "pretraining_checkpoints_verified": len(run["pretraining"]),
                    "predictions_masks_scores_reproduced": True, "elapsed_seconds": time.perf_counter() - started,
                    "test_2025_evaluated": False}
    write_json(args.output_dir / "verification.json", verification)
    print(f"Verified {len(run['fits'])} fits and {len(run['pretraining'])} pretraining checkpoints", flush=True)


def write_summary(path, result):
    years = [str(y) for y in result["config"]["development_years"]]
    lines = ["# R3 regular-season rate development results", "",
             "S is the position/target-balanced rate MAE over transfer-training scales (lower is better); "
             "S selection = mean of the 2023 and 2024 seed-mean scores. 2025 was not evaluated.", "",
             "| Variant | Config | 2023 | 2024 | S | S excl. flagged | GP MAE 2023 | GP MAE 2024 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, chosen in sorted(result["selected"].items(), key=lambda item: item[1]["selection_score"]):
        by_year = chosen["by_year"]
        lines.append(f"| {name} | c{chosen['configuration_index']} | {by_year[years[0]]['mean_score']:.4f} | "
                     f"{by_year[years[1]]['mean_score']:.4f} | {chosen['selection_score']:.4f} | "
                     f"{chosen['sensitivity_selection_score']:.4f} | {by_year[years[0]]['games_mae']:.3f} | "
                     f"{by_year[years[1]]['games_mae']:.3f} |")
    lines += ["", "| Difference (model minus reference) | S | 2023 | 2024 |", "| --- | ---: | ---: | ---: |"]
    for name, item in result["differences"].items():
        lines.append(f"| {name} | {item['selection_score']:+.4f} | {item['by_year'][years[0]]:+.4f} | "
                     f"{item['by_year'][years[1]]:+.4f} |")
    lines += ["", "Point differences of selected configurations only; grouped paired intervals are R4.", "",
              "| Converter | alpha | Held-out GP MAE | Clipped at 1 | Clipped at 14 |", "| --- | ---: | ---: | ---: | ---: |"]
    for year, item in result["converters"].items():
        held = item["heldout"]
        lines.append(f"| {year} | {item['selected']['alpha']:g} | {held['games_mae']:.3f} | "
                     f"{held['clipped_at_1']:.3f} | {held['clipped_at_games_max']:.3f} |")
    compute = ", ".join(f"{k} {v / 3600:.3f}" for k, v in result["compute_seconds"].items())
    lines += ["", f"Development CPU hours: {result['development_device_hours']:.4f} ({compute}); "
              f"cumulative {result['cumulative_development_hours']:.4f}."]
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pilot", "development", "verify"))
    parser.add_argument("--config", type=Path, default=Path("config/regular_season_rates_dev.json"))
    parser.add_argument("--prior-pilot", type=Path, help="Earlier pilot whose cumulative pilot hours carry forward")
    parser.add_argument("--pilot", type=Path, help="Pilot matching the current implementation (development)")
    parser.add_argument("--prior-failed-run", type=Path, help="Failed development run whose compute carries forward")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/regular_season_rates/pilot"))
    args = parser.parse_args()
    if args.mode == "development" and args.pilot is None:
        parser.error("development requires --pilot")
    with threadpool_limits(limits=1):
        {"pilot": run_pilot, "development": run_development, "verify": run_verify}[args.mode](args)


if __name__ == "__main__":
    main()
