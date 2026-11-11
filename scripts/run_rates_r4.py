"""R4 regular-season rate robustness and original-forecast comparison.

`run` checks the verified R3 run, estimates and performs the eight athlete-purged matrix refits, then
writes a deterministic report: grouped paired intervals, slices, the GRU order diagnostic, the purge
sensitivity, the original-forecast comparison and a development selection record. `verify` reloads every
purged checkpoint and recomputes the report from saved predictions. 2025 is never touched.
"""

import argparse
import collections
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import phase2_models
from phase2_models import POSITIONS, digest
from rate_models import (build_network, evaluation_scales, load_dataset, partition, predict_rates, rate_pair,
                         supervised)
from run_phase5 import grouped_interval
from run_rates import (KIND_SUFFIX, RATES, VARIANTS, converters, fold_data, neural_fit, neural_transforms, pretrain,
                       score, variant_name, write_json)

HERE = Path(__file__)
SCRIPTS = [HERE] + [HERE.with_name(n) for n in ("run_rates.py", "rate_models.py", "phase2_models.py", "run_phase5.py")]
ORIGINAL_TO_NEW = {"persistence": "persistence", "mlp_scratch_h3_player": "mlp_h3_player",
                   "mlp_scratch_h3_destination": "mlp_h3_destination", "gru_scratch_h3_player": "gru_h3_player",
                   "gru_scratch_h3_destination": "gru_h3_destination"}


# ---------- inputs ----------

def load_inputs(config_path):
    config = json.loads(config_path.read_text())
    dev = json.loads(Path(config["development_config"]).read_text())
    budget = json.loads(Path(config["compute"]["budget_contract"]).read_text())["compute_budget"]
    manifest, rows = load_dataset(dev["dataset_dir"], dev["dataset_version"])
    r3_path = Path(config["development_run"])
    r3 = json.loads(r3_path.read_text())
    verification = json.loads(Path(config["development_verification"]).read_text())
    current_scripts = {str(p): digest(p) for p in SCRIPTS if p.name in ("run_rates.py", "rate_models.py", "phase2_models.py")}
    if (r3["status"] != "complete" or verification["run_sha256"] != digest(r3_path)
            or not verification["predictions_masks_scores_reproduced"] or r3["scripts"] != current_scripts
            or r3["flat_sha256"] != manifest["outputs"]["flat.jsonl"]["sha256"] or r3["config"] != dev
            or r3["test_2025_evaluated"] or digest(config["development_pilot"]) != r3["pilot_sha256"]):
        raise ValueError("R4 requires the verified, complete R3 run with unchanged code, config and data")
    if config["prior_run"] != config["development_run"]:
        raise ValueError("R4 compute chains from the R3 development run")
    return config, dev, budget, manifest, rows, r3


def r3_predictions(directory):
    groups = collections.defaultdict(dict)
    for line in (Path(directory) / "predictions.jsonl").open():
        record = json.loads(line)
        groups[(record["variant"], record["configuration_index"], record["year"])].setdefault(record["seed"], []).append(record)
    return groups


def seed_arrays(groups, variant, index, year, rows, field="rates"):
    """Seed-ordered prediction arrays aligned to rows (by example id)."""
    out = []
    for seed in sorted(groups[(variant, index, year)]):
        by_id = {r["example_id"]: r[field] for r in groups[(variant, index, year)][seed]}
        out.append(np.array([by_id[r["example_id"]] for r in rows], dtype=float))
    return out


# ---------- scoring ----------

def normalized(rows, predictions, scales):
    """Seed-mean |error| / scale, shape (rows, 2), on complete rate pairs."""
    truth = np.array([r["targets"][:2] for r in rows])
    positions = np.array([POSITIONS.index(r["position"]) for r in rows])
    return np.mean([np.abs(p - truth) / scales[positions] for p in predictions], axis=0)


def slice_score(rows, errors):
    """S if every position is present; else None."""
    positions = np.array([r["position"] for r in rows])
    if set(positions) != set(POSITIONS):
        return None
    return float(np.mean([errors[positions == p].mean(axis=0) for p in POSITIONS]))


def raw_errors(rows, predictions, truth_index=(0, 1)):
    """Seed-mean raw MAE/RMSE per position and target."""
    truth = np.array([[r["targets"][j] for j in truth_index] for r in rows])
    result = {}
    for position in POSITIONS:
        mask = np.array([r["position"] == position for r in rows])
        if mask.any():
            result[position] = {"n": int(mask.sum()), **{t: {
                "mae": float(np.mean([np.abs(p[mask, j] - truth[mask, j]).mean() for p in predictions])),
                "rmse": float(np.mean([np.sqrt(((p[mask, j] - truth[mask, j]) ** 2).mean()) for p in predictions]))}
                for j, t in enumerate(RATES)}}
    return result


def intervals(folds, reference, model, bootstrap):
    return {g: grouped_interval(folds, reference, model, bootstrap["repetitions"], g) for g in bootstrap["groupings"]}


def history_depth(row):
    return sum(any(row["history_mask"][s * 5:s * 5 + 2]) for s in range(3))


def complete_input(row):
    return all(row["history_mask"][10:15]) and all(row["destination_mask"])


# ---------- athlete purge ----------

def purged_fold_data(manifest, rows, year, minimum):
    """Manifest athlete-purged partitions, inner-validation athletes removed from other internal partitions."""
    fold = manifest["folds"][str(year)]
    heldout_ids = {rows[k]["player_id"] for k in fold["partitions"]["heldout"]}
    inner_ids = {rows[k]["player_id"] for k in fold["athlete_purged_partitions"]["internal_transfer_validation"]}
    keys = {}
    for name, members in fold["athlete_purged_partitions"].items():
        if any(rows[k]["player_id"] in heldout_ids for k in members):
            raise ValueError(f"Held-out athlete remains in purged {name}")
        if name.startswith("internal_") and name != "internal_transfer_validation":
            members = [k for k in members if rows[k]["player_id"] not in inner_ids]
        keys[name] = members
    keys["heldout"] = fold["partitions"]["heldout"]
    view = {"partitions": keys}
    part = {"heldout": partition(rows, view, "heldout", year + 1),
            "transfer_train": partition(rows, view, "transfer_train", year),
            "internal_transfer_train": partition(rows, view, "internal_transfer_train", year - 1),
            "internal_transfer_validation": partition(rows, view, "internal_transfer_validation", year)}
    for prefix, boundary in (("", year), ("internal_", year - 1)):
        corpus = partition(rows, view, prefix + "pretraining", boundary)
        training = partition(rows, view, prefix + "pretraining_duration_train", boundary - 1)
        validation = partition(rows, view, prefix + "pretraining_duration_validation", boundary)
        ids = [{r["example_id"] for r in x} for x in (training, validation, corpus)]
        if (any(r["outcome_year"] != boundary - 1 for r in validation) or ids[0] & ids[1] or ids[0] | ids[1] != ids[2]
                or any(r["cohort"] != "same_school" for r in corpus)):
            raise ValueError("Purged pretraining partitions must disjointly cover the permitted corpus")
        part.update({prefix + "pretraining": corpus, prefix + "pretraining_duration_train": training,
                     prefix + "pretraining_duration_validation": validation})
    if any(r["outcome_year"] != year for r in part["heldout"]) or \
            any(r["outcome_year"] != year - 1 for r in part["internal_transfer_validation"]):
        raise ValueError("Purged validation seasons are wrong")
    for name, members in part.items():
        excluded = heldout_ids if not name.startswith("internal_") or name == "internal_transfer_validation" \
            else heldout_ids | inner_ids
        if name != "heldout" and any(r["player_id"] in excluded for r in members):
            raise ValueError(f"Purge leak in {name}")
    scales = {v: {"outer": evaluation_scales(part["transfer_train"], minimum, v),
                  "inner": evaluation_scales(part["internal_transfer_train"], minimum, v)} for v in VARIANTS}
    return {"part": part, "scales": scales}


def purge_plan(config, r3, ctx, budget):
    """Purged fits with optimizer-step ceilings."""
    plan, batch = [], budget["batch_size"]
    for variant in config["athlete_purge"]["models"]:
        family, kind = variant.split("_")[0], "rates_pretrained" if "_pretrained_" in variant else "rates_scratch"
        context = variant.endswith("destination")
        if variant_name(family + KIND_SUFFIX[kind], 3, context) != variant:
            raise ValueError(f"Unexpected purge variant {variant}")
        index = r3["selected"][variant]["configuration_index"]
        for year in r3["config"]["development_years"]:
            part = ctx["folds"][year]["part"]
            transfer = sum(math.ceil(len(supervised(part[n])) / batch) for n in ("internal_transfer_train", "transfer_train"))
            plan.append({"variant": variant, "family": family, "kind": kind, "context": context, "index": index,
                         "year": year, "steps_per_seed": transfer * budget["max_transfer_epochs"]})
    encoders = sorted({(e["family"], e["index"], e["year"]) for e in plan if e["kind"] == "rates_pretrained"})
    pretraining = []
    for family, index, year in encoders:
        part = ctx["folds"][year]["part"]
        steps = sum(math.ceil(len(supervised(part[p + n])) / batch)
                    for p in ("", "internal_") for n in ("pretraining_duration_train", "pretraining"))
        pretraining.append({"family": family, "index": index, "year": year,
                            "steps_per_seed": steps * budget["max_pretraining_epochs"]})
    return plan, pretraining


def estimate_hours(plan, pretraining, pilot, seeds):
    timed = {(m["kind"], m["family"], m["context"]): m["seconds_per_step"] for m in pilot["measurements"]}
    seconds = sum(e["steps_per_seed"] * timed[("rates_scratch", e["family"], e["context"])] for e in plan)
    seconds += sum(e["steps_per_seed"] * timed[("pretraining", e["family"], False)] for e in pretraining)
    return 2 * seconds * len(seeds) / 3600


def run_purge(config, dev, budget, r3, ctx, directory):
    """Selected matrix configurations refit at purged boundaries; returns fit logs."""
    plan, _ = purge_plan(config, r3, ctx, budget)
    ctx["checkpoints"], ctx["pretraining_dir"] = directory / "checkpoints", directory / "pretraining"
    ctx["checkpoints"].mkdir(parents=True)
    ctx["pretraining_dir"].mkdir()
    fits, encoders, reports = [], {}, []
    with (directory / "predictions.jsonl").open("w") as ctx["stream"]:
        for entry in plan:
            settings = dev["neural"][entry["family"]][entry["index"]]
            if r3["selected"][entry["variant"]]["settings"] != settings:
                raise ValueError("Selected settings differ from the frozen grid")
            for seed in dev["seeds"]:
                sources = None
                if entry["kind"] == "rates_pretrained":
                    key = (entry["family"], entry["index"], entry["year"], seed)
                    if key not in encoders:
                        encoders[key] = {}
                        for stage in ("inner", "outer"):
                            state, report = pretrain(ctx, entry["family"], entry["index"], settings, entry["year"],
                                                     stage == "inner", seed)
                            reports.append(report)
                            encoders[key][stage] = (state, report)
                    sources = encoders[key]
                fit = neural_fit(ctx, entry["kind"], entry["family"], 3, entry["context"], entry["index"], settings,
                                 entry["year"], seed, sources)
                fits.append(fit)
                print(f"purged {fit['variant']} {fit['year']} s{seed}: duration {fit['duration']}", flush=True)
    return fits, reports


# ---------- original forecasts ----------

def original_forecasts(config, rows):
    """Hash-pinned archived Phase 5 frozen-model predictions, with every recorded fit metric reproduced."""
    contract_path, run_path = Path(config["original_contract"]), Path(config["original_run"])
    contract, p5 = json.loads(contract_path.read_text()), json.loads(run_path.read_text())
    original_manifest, original_rows = phase2_models.load_dataset(Path(config["original_dataset_dir"]))
    pinned = json.loads(Path(config["original_verification"]).read_text())
    if (digest(contract_path) != config["original_contract_sha256"] or pinned["frozen_contract_sha256"] != digest(contract_path)
            or pinned["run_sha256"] != digest(run_path)):
        raise ValueError("Original frozen contract or Phase 5 run differs from the pinned verification")
    if (digest(run_path) != contract["phase5_run_sha256"] or contract["test_2025_evaluated"]
            or original_manifest["outputs"]["flat.jsonl"]["sha256"] != contract["flat_sha256"]
            or digest(Path(config["original_dataset_dir"]) / "manifest.json") != contract["dataset_manifest_sha256"]):
        raise ValueError("Original contract, Phase 5 run or retrospective-v1 dataset changed")
    archives, out = {}, {}
    for name, model in contract["models"].items():
        candidate = p5["candidates"][model["source_candidate"]]
        source = candidate["source_dir"]
        if source not in archives:  # verify against the source run itself, as Phase 5 did
            path, run_file = Path(source) / "predictions.jsonl", Path(source) / "run.json"
            if (digest(path) != contract["source_runs"][source]["predictions_sha256"]
                    or digest(run_file) != contract["source_runs"][source]["run_sha256"]):
                raise ValueError(f"Archived source run changed: {source}")
            groups = collections.defaultdict(list)
            for line in path.open():
                r = json.loads(line)
                groups[(r["variant"], r["configuration_index"], r["year"], r["seed"])].append(r)
            archives[source] = (groups, json.loads(run_file.read_text()))
        groups, source_run = archives[source]
        diagnostic = "treatments" in source_run["config"]
        variant, index = candidate["variant"], candidate["configuration_index"]
        seeds = contract["seeds"] if candidate["encoder"] in ("mlp", "gru") else [0]
        by_year = {}
        for year in (2023, 2024):
            fold = original_manifest["folds"][str(year)]
            heldout = [original_rows[k] for k in fold["partitions"]["heldout"]]
            for seed in seeds:
                records = groups[(variant, index, year, seed)]
                if [r["example_id"] for r in records] != [r["example_id"] for r in heldout]:
                    raise ValueError(f"{name}: archived rows differ from the frozen held-out order")
                fits = [f for f in source_run["fits"] if f.get("treatment" if diagnostic else "variant") == variant
                        and f["year"] == year and f.get("seed", 0) == seed
                        and (diagnostic or f.get("configuration_index", 0) == index)]
                if len(fits) != 1:
                    raise ValueError(f"{name}: missing or duplicate source fit")
                expected = fits[0]["metrics"]["development"] if diagnostic else fits[0]["metrics"]
                prediction = np.array([r["prediction"] for r in records])
                if phase2_models.metrics(heldout, prediction, fold["evaluation_yards_scales_ddof0"]) != expected:
                    raise ValueError(f"{name}: archived predictions do not reproduce recorded metrics")
                by_year.setdefault(year, []).append(prediction)
        out[name] = {"source_candidate": model["source_candidate"], "source_dir": source, "totals": by_year,
                     "development_selection_score": model["development_selection_score"]}
    for year in (2023, 2024):
        heldout = original_manifest["folds"][str(year)]["partitions"]["heldout"]
        for key in heldout:
            old, new = original_rows[key], rows[key]
            if [m for m in old["target_mask"]] != new["totals_mask"] or \
                    [v for v in old["targets"]] != new["totals"]:
                raise ValueError(f"{key}: original totals labels differ from the rate dataset")
    return {"models": out, "champion": contract["champion"], "manifest": original_manifest, "rows": original_rows,
            "lineage": {"contract_sha256": digest(contract_path), "phase5_run_sha256": contract["phase5_run_sha256"],
                        "flat_sha256": contract["flat_sha256"], "source_runs": contract["source_runs"]}}


def totals_metrics(heldout, predictions, scales):
    """Original totals metrics (raw MAE/RMSE, normalized-yards score), seed means."""
    per_seed = [phase2_models.metrics(heldout, p, scales) for p in predictions]
    result = {"normalized_yards_score": float(np.mean([m["primary_score"] for m in per_seed])), "by_position": {}}
    for position in POSITIONS:
        result["by_position"][position] = {t: {"n": per_seed[0]["by_position"][position][t]["n"],
                                               **{k: float(np.mean([m["by_position"][position][t][k] for m in per_seed]))
                                                  for k in ("mae", "rmse")}} for t in ("count", "yards")}
    return result


def yards_row_errors(heldout, predictions, scales):
    truth = np.array([r["targets"][1] for r in heldout])
    s = np.array([scales[r["position"]] for r in heldout])
    return np.mean([np.abs(p[:, 1] - truth) / s for p in predictions], axis=0)


# ---------- report ----------

def report(config, dev, manifest, rows, r3, groups, purged_groups, purged_scales, original):
    years, bootstrap = dev["development_years"], config["bootstrap"]
    folds = {y: fold_data(manifest, rows, y, manifest["config"]["scale_min_training_rate_pairs"]) for y in years}
    cohorts = {y: [r for r in folds[y]["part"]["heldout"] if rate_pair(r)] for y in years}
    scales = {y: folds[y]["scales"]["all_accepted"]["outer"] for y in years}
    selected = r3["selected"]
    preds = {v: {y: seed_arrays(groups, v, s["configuration_index"], y, cohorts[y]) for y in years}
             for v, s in selected.items()}
    errors = {v: {y: normalized(cohorts[y], preds[v][y], scales[y]) for y in years} for v in selected}
    for v, s in selected.items():
        for y in years:
            if not math.isclose(slice_score(cohorts[y], errors[v][y]), s["by_year"][str(y)]["mean_score"], rel_tol=1e-12):
                raise ValueError(f"{v} {y}: recomputed score differs from R3")
    result = {"contract_version": config["contract_version"], "test_2025_evaluated": False}

    # Paired intervals: full cohort and complete input
    full = {y: {"rows": cohorts[y]} for y in years}
    masks = {y: np.array([complete_input(r) for r in cohorts[y]]) for y in years}
    complete = {y: {"rows": [r for r, keep in zip(cohorts[y], masks[y]) if keep]} for y in years}
    complete_supported = all({r["position"] for r in complete[y]["rows"]} == set(POSITIONS) for y in years)
    paired = {}
    for name, item in r3["differences"].items():
        model, reference = item["model"], item["reference"]
        rowwise = {v: {y: errors[v][y].mean(axis=1) for y in years} for v in (model, reference)}
        paired[name] = {"model": model, "reference": reference, "all": intervals(full, rowwise[reference], rowwise[model], bootstrap)}
        if complete_supported:
            paired[name]["complete_input"] = intervals(
                complete, {y: rowwise[reference][y][masks[y]] for y in years},
                {y: rowwise[model][y][masks[y]] for y in years}, bootstrap)
    result["paired"] = {"complete_input_supported": complete_supported, "comparisons": paired}

    # Slices
    source, source_path = {}, Path(dev["dataset_dir"]) / "source.jsonl"
    if digest(source_path) != manifest["outputs"]["source.jsonl"]["sha256"]:
        raise ValueError("source.jsonl does not match the dataset manifest")
    for line in source_path.open():
        record = json.loads(line)
        if record["example_id"] in {r["example_id"] for y in years for r in cohorts[y]}:
            source[record["example_id"]] = record["games_tier"]
    games_bins = config["slices"]["outcome_games"]
    definitions = {"all": lambda r: True, "complete_input": complete_input,
                   **{f"history_{d}": (lambda d: lambda r: min(history_depth(r), 2) == d)(d) for d in (0, 1, 2)},
                   **{f"tier_{t}": (lambda t: lambda r: source[r["example_id"]] == t)(t) for t in config["slices"]["source_tier"]},
                   **{f"games_{k}": (lambda lo, hi: lambda r: lo <= r["targets"][2] <= hi)(*b) for k, b in games_bins.items()}}
    if any(source[r["example_id"]] not in config["slices"]["source_tier"] for y in years for r in cohorts[y]):
        raise ValueError("A rate pair has an undeclared source tier")
    slices = {}
    for label, keep in definitions.items():
        slices[label] = {}
        for y in years:
            mask = np.array([keep(r) for r in cohorts[y]])
            subset = [r for r, k in zip(cohorts[y], mask) if k]
            slices[label][str(y)] = {
                "rows": len(subset), "by_position_rows": {p: sum(r["position"] == p for r in subset) for p in POSITIONS},
                "models": {v: {"score": slice_score(subset, errors[v][y][mask]),
                               "raw": raw_errors(subset, [p[mask] for p in preds[v][y]])} for v in selected}}
    result["slices"] = slices

    # Verified GP = 0
    zero = {}
    for y in years:
        held = folds[y]["part"]["heldout"]
        rows_zero = [r for r in held if r["target_mask"][2] and r["targets"][2] == 0]
        zero[str(y)] = {"rows": [r["example_id"] for r in rows_zero], "games_forecast": {
            v: [float(np.mean(a)) for a in np.array(seed_arrays(groups, v, s["configuration_index"], y, rows_zero, "games")).T]
            for v, s in selected.items()} if rows_zero else {}}
    result["verified_zero_games"] = zero

    # GRU order diagnostic
    order = {}
    ctx = {"config": dev, "transforms": {}, "folds": folds}
    for variant in config["order_diagnostic"]["models"]:
        index = selected[variant]["configuration_index"]
        normal_err, reversed_err, subsets = {}, {}, {}
        for y in years:
            subset = [r for r in cohorts[y] if history_depth(r) >= 2]
            subsets[y] = {"rows": subset}
            normal, flipped = [], []
            for fit in sorted((f for f in r3["fits"] if f["variant"] == variant and f["configuration_index"] == index
                               and f["year"] == y), key=lambda f: f["seed"]):
                model, pre, transform = load_neural(ctx, fit)
                normal.append(predict(model, pre, transform, subset, False))
                flipped.append(predict(model, pre, transform, subset, True))
            if not np.array_equal(np.array(normal), np.array(seed_arrays(groups, variant, index, y, subset))):
                raise ValueError(f"{variant}: reloaded predictions differ from R3")
            normal_err[y] = normalized(subset, normal, scales[y]).mean(axis=1)
            reversed_err[y] = normalized(subset, flipped, scales[y]).mean(axis=1)
        order[variant] = {"rows": {str(y): len(subsets[y]["rows"]) for y in years},
                          "reversed_minus_normal": intervals(subsets, normal_err, reversed_err, bootstrap)}
    result["order_diagnostic"] = order

    # Athlete purge
    purge = {}
    purged_errors_own, purged_errors_frozen = {}, {}
    for variant in config["athlete_purge"]["models"]:
        index = selected[variant]["configuration_index"]
        own = {y: normalized(cohorts[y], seed_arrays(purged_groups, variant, index, y, cohorts[y]), purged_scales[y]) for y in years}
        frozen = {y: normalized(cohorts[y], seed_arrays(purged_groups, variant, index, y, cohorts[y]), scales[y]) for y in years}
        purged_errors_own[variant], purged_errors_frozen[variant] = own, frozen
        purge[variant] = {"configuration_index": index,
                          "purged_scales_score": {str(y): slice_score(cohorts[y], own[y]) for y in years},
                          "frozen_scales_score": {str(y): slice_score(cohorts[y], frozen[y]) for y in years},
                          "unpurged_score": {str(y): selected[variant]["by_year"][str(y)]["mean_score"] for y in years},
                          "purged_minus_unpurged": intervals(full, {y: errors[variant][y].mean(axis=1) for y in years},
                                                             {y: frozen[y].mean(axis=1) for y in years}, bootstrap)}
    within = {}
    for name, item in r3["differences"].items():
        if item["model"] in purged_errors_own and item["reference"] in purged_errors_own:
            within[name] = intervals(full, {y: purged_errors_own[item["reference"]][y].mean(axis=1) for y in years},
                                     {y: purged_errors_own[item["model"]][y].mean(axis=1) for y in years}, bootstrap)
    result["athlete_purge"] = {"models": purge, "within_purge": within,
                               "purged_scales": {str(y): purged_scales[y].tolist() for y in years}}

    # Selection record
    rate_suite = [v for v in selected if not v.endswith(("_totals_h3_player", "_totals_h3_destination"))]
    order_rank = {k: i for i, k in enumerate(dev["comparison_order"])}

    def rank(v):
        group = ("persistence" if v == "persistence" else "ridge" if v.startswith("ridge") else "boosted_tree"
                 if v.startswith("boosted_tree") else "mlp_scratch" if v.startswith("mlp_h") else "matrix")
        return (selected[v]["selection_score"], order_rank[group])
    champion = min(rate_suite, key=rank)
    durations = {v: {str(y): {f["seed"]: f["duration"] for f in r3["fits"] if f["variant"] == v
                              and f["configuration_index"] == s["configuration_index"] and f["year"] == y}
                     for y in years} for v, s in selected.items()}
    result["selection_record"] = {
        "champion": champion, "rule": config["selection_record"]["champion"],
        "variants": {v: {"configuration_index": s["configuration_index"], "settings": s["settings"],
                         "selection_score": s["selection_score"],
                         "by_year": {y: s["by_year"][y]["mean_score"] for y in s["by_year"]},
                         "durations_by_year_seed": durations[v]} for v, s in selected.items()}}

    # Original forecasts
    result["original_comparison"] = original_comparison(config, dev, folds, cohorts, scales, selected, groups, errors,
                                                        original, champion, bootstrap, r3["converters"])
    return result


def original_comparison(config, dev, folds, cohorts, scales, selected, groups, errors, original, champion, bootstrap,
                        r3_converters):
    years = dev["development_years"]
    ctx = {"config": dev, "transforms": {}, "folds": folds}
    lineage = {}
    for y in years:
        lineage[str(y)] = converters(ctx, y)
        if json.loads(json.dumps(lineage[str(y)])) != r3_converters[str(y)]:
            raise ValueError(f"{y}: reproduced converter differs from R3")
    converter = {y: folds[y]["converter_heldout"] for y in years}
    heldout = {y: folds[y]["part"]["heldout"] for y in years}
    index_of = {y: {r["example_id"]: i for i, r in enumerate(heldout[y])} for y in years}
    original_heldout = {y: [original["rows"][k] for k in original["manifest"]["folds"][str(y)]["partitions"]["heldout"]]
                        for y in years}
    if any([r["example_id"] for r in original_heldout[y]] != [r["example_id"] for r in heldout[y]] for y in years):
        raise ValueError("Original and rate held-out rows differ")
    original_scales = {y: original["manifest"]["folds"][str(y)]["evaluation_yards_scales_ddof0"] for y in years}
    rates_orig, totals_orig = {}, {}
    for name, item in original["models"].items():
        rates_orig[name], totals_orig[name] = {}, {}
        for y in years:
            idx = np.array([index_of[y][r["example_id"]] for r in cohorts[y]])
            rates_orig[name][y] = [p[idx] / converter[y][idx, None] for p in item["totals"][y]]
            totals_orig[name][y] = item["totals"][y]
    rate_err = {f"original:{n}": {y: normalized(cohorts[y], rates_orig[n][y], scales[y]) for y in years} for n in rates_orig}
    rate_err.update({f"new:{v}": errors[v] for v in selected})
    oracle = {}
    for n in rates_orig:
        oracle[n] = {}
        for y in years:
            idx = np.array([index_of[y][r["example_id"]] for r in cohorts[y]])
            games = np.array([r["targets"][2] for r in cohorts[y]])
            oracle[n][str(y)] = slice_score(cohorts[y], normalized(cohorts[y], [p[idx] / games[:, None] for p in totals_orig[n][y]], scales[y]))
    # Reverse oracle: new rates x realized GP as totals, on original-cohort rows with a GP label (GP = 0 gives 0 totals)
    totals_oracle = {}
    for v, s in selected.items():
        totals_oracle[v] = {}
        for y in years:
            labeled = [r for r in heldout[y] if r["target_mask"][2]]
            idx = np.array([index_of[y][r["example_id"]] for r in labeled])
            games = np.array([r["targets"][2] for r in labeled])
            rates = seed_arrays(groups, v, s["configuration_index"], y, labeled)
            truth = [original["rows"][r["example_id"]] for r in labeled]
            totals_oracle[v][str(y)] = {
                "rows": len(labeled), "normalized_yards_mae_by_position": {
                    p: float(np.mean([np.mean([abs(rt[i, 1] * games[i] - truth[i]["targets"][1]) / original_scales[y][p]
                                               for i in range(len(labeled)) if truth[i]["position"] == p]) for rt in rates]))
                    for p in POSITIONS}}
            totals_oracle[v][str(y)]["normalized_yards_score"] = float(np.mean(
                list(totals_oracle[v][str(y)]["normalized_yards_mae_by_position"].values())))
    # New rate x GP totals
    new_totals, new_totals_own = {}, {}
    for v, s in selected.items():
        new_totals[v], new_totals_own[v] = {}, {}
        for y in years:
            rates = seed_arrays(groups, v, s["configuration_index"], y, heldout[y])
            own = seed_arrays(groups, v, s["configuration_index"], y, heldout[y], "games")
            new_totals[v][y] = [r * converter[y][:, None] for r in rates]
            new_totals_own[v][y] = [r * g[:, None] for r, g in zip(rates, own)]
    totals_err = {f"original:{n}": {y: yards_row_errors(original_heldout[y], totals_orig[n][y], original_scales[y]) for y in years}
                  for n in totals_orig}
    totals_err.update({f"new:{v}": {y: yards_row_errors(original_heldout[y], new_totals[v][y], original_scales[y]) for y in years}
                       for v in selected})
    totals_rows = {y: [r for r in original_heldout[y]] for y in years}
    if any(not r["target_mask"][1] for y in years for r in totals_rows[y]):
        raise ValueError("Original totals cohort requires complete yards labels")
    rate_table = {k: {str(y): slice_score(cohorts[y], e[y]) for y in years} for k, e in rate_err.items()}
    raw_rates = {f"original:{n}": {str(y): raw_errors(cohorts[y], rates_orig[n][y]) for y in years} for n in rates_orig}
    totals_table = {}
    for n in totals_orig:
        totals_table[f"original:{n}"] = {str(y): totals_metrics(original_heldout[y], totals_orig[n][y], original_scales[y]) for y in years}
    for v in selected:
        totals_table[f"new:{v}"] = {str(y): totals_metrics(original_heldout[y], new_totals[v][y], original_scales[y]) for y in years}
        totals_table[f"new:{v}:own_gp"] = {str(y): totals_metrics(original_heldout[y], new_totals_own[v][y], original_scales[y])
                                           for y in years}
    pairs = [("original:gru_scratch_h3_player", f"new:{champion}"),
             ("original:gru_scratch_h3_player", "new:gru_pretrained_h3_destination"),
             ("original:persistence", "new:persistence")]
    for n in original["models"]:
        target = ORIGINAL_TO_NEW.get(n, n)
        if target not in selected:
            raise ValueError(f"Original model {n} has no new counterpart {target}")
        if n != "persistence":
            pairs.append((f"original:{n}", f"new:{target}"))
    full = {y: {"rows": cohorts[y]} for y in years}
    totals_full = {y: {"rows": totals_rows[y]} for y in years}
    paired = {}
    for reference, model in dict.fromkeys(pairs):
        paired[f"{model}_minus_{reference}"] = {
            "rates": intervals(full, {y: rate_err[reference][y].mean(axis=1) for y in years},
                               {y: rate_err[model][y].mean(axis=1) for y in years}, bootstrap),
            "totals_normalized_yards": intervals(totals_full, totals_err[reference], totals_err[model], bootstrap)}
    retention = {str(y): {"original_heldout": len(original_heldout[y]), "rate_pairs": len(cohorts[y]),
                          "rate_pairs_with_original_forecasts": len(cohorts[y])} for y in years}
    return {"lineage": {**original["lineage"], "converter": lineage}, "champion_original": original["champion"],
            "champion_new": champion, "retention": retention, "rate_scores": rate_table, "rate_raw_original": raw_rates,
            "rate_oracle_realized_gp": oracle, "totals_oracle_realized_gp": totals_oracle, "totals": totals_table, "paired": paired,
            "notes": {"rate_conversion": config["original_comparison"]["rate_conversion"],
                      "totals_construction": config["original_comparison"]["totals_construction"],
                      "oracle": config["original_comparison"]["oracle"]}}


def load_neural(ctx, fit):
    if digest(fit["checkpoint"]) != fit["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint changed: {fit['checkpoint']}")
    saved = torch.load(fit["checkpoint"], weights_only=True)
    mode = "totals" if fit["kind"] == "totals_control" else "rates"
    pre, transform = neural_transforms(ctx, fit["year"], False, fit["history"], fit["context"], mode)
    if saved["preprocessing"] != pre.metadata() or saved["targets"] != transform.metadata():
        raise ValueError(f"{fit['checkpoint']}: transforms differ")
    model = build_network(saved["settings"], pre.features(ctx["folds"][fit["year"]]["part"]["heldout"][:1]), saved["family"])
    model.load_state_dict(saved["state_dict"])
    return model, pre, transform


def predict(model, pre, transform, rows, reverse):
    features = {k: torch.from_numpy(v) for k, v in pre.features(rows).items()}
    if reverse:
        features["sequence"] = features["sequence"].flip(1)  # tokens keep their masks, roster flags and offsets
    model.eval()
    with torch.no_grad():
        output = model(features).numpy()
    return transform.inverse(output.astype(np.float64), rows)[:, :2]


# ---------- modes ----------

def provenance(config_path, config, r3_path):
    return {"config_sha256": digest(config_path), "development_run_sha256": digest(r3_path),
            "scripts": {str(p): digest(p) for p in SCRIPTS}}


def run(args):
    config, dev, budget, manifest, rows, r3 = load_inputs(args.config)
    consumed = r3["cumulative_development_hours"]
    if args.prior_failed_run is not None:
        failed = json.loads(args.prior_failed_run.read_text())
        if failed["status"] != "failed" or failed["config_sha256"] != digest(args.config) or \
                failed["development_run_sha256"] != digest(config["development_run"]) or \
                failed["cumulative_development_hours"] < consumed:
            raise ValueError("Prior failed run must use this contract and account for R3 compute")
        consumed = failed["cumulative_development_hours"]
    remaining = budget["development_device_hours"] - consumed
    if args.output_dir.exists():
        raise FileExistsError(f"Use a new output directory to preserve previous runs: {args.output_dir}")
    torch.set_num_threads(dev["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    minimum = manifest["config"]["scale_min_training_rate_pairs"]
    years = dev["development_years"]
    ctx = {"config": dev, "budget": budget, "minimum": minimum, "transforms": {}, "deadline": started + remaining * 3600,
           "folds": {y: purged_fold_data(manifest, rows, y, minimum) for y in years}}
    plan, pretraining = purge_plan(config, r3, ctx, budget)
    estimate = estimate_hours(plan, pretraining, json.loads(Path(config["development_pilot"]).read_text()), dev["seeds"])
    if estimate > remaining:
        raise RuntimeError(f"Purge estimate {estimate:.3f} h exceeds the remaining {remaining:.3f} h")
    args.output_dir.mkdir(parents=True)
    result = {"created_at": datetime.now(timezone.utc).isoformat(), **provenance(args.config, config, Path(config["development_run"])),
              "config": config, "status": "running", "prior_development_hours": consumed,
              "prior_failed_run_sha256": digest(args.prior_failed_run) if args.prior_failed_run else None,
              "estimated_purge_hours_with_2x_margin": estimate, "purge_plan": {"fits": plan, "pretraining": pretraining},
              "purge_partition_sizes": {str(y): {k: len(v) for k, v in ctx["folds"][y]["part"].items()} for y in years},
              "test_2025_evaluated": False}

    def account(status):
        result["status"] = status
        result["elapsed_seconds"] = time.perf_counter() - started
        result["development_device_hours"] = result["elapsed_seconds"] / 3600
        result["cumulative_development_hours"] = consumed + result["development_device_hours"]
        write_json(args.output_dir / "run.json", result)

    try:
        account("running")
        purge_dir = args.output_dir / "purge"
        fits, reports = run_purge(config, dev, budget, r3, ctx, purge_dir)
        result.update(purge_fits=fits, purge_pretraining=reports,
                      purge_predictions_sha256=digest(purge_dir / "predictions.jsonl"))
        result["purge_seconds"] = time.perf_counter() - started
        account("analyzing")
        original = original_forecasts(config, rows)
        analysis = report(config, dev, manifest, rows, r3, r3_predictions(Path(config["development_run"]).parent),
                          r3_predictions(purge_dir), {y: ctx["folds"][y]["scales"]["all_accepted"]["outer"] for y in years},
                          original)
        write_json(args.output_dir / "report.json", analysis)
        result["report_sha256"] = digest(args.output_dir / "report.json")
        account("analyzing")
        if result["cumulative_development_hours"] > budget["development_device_hours"]:
            raise RuntimeError("Development compute budget exhausted")
    except BaseException:
        account("failed")
        raise
    write_summary(args.output_dir / "summary.md", analysis)
    account("complete")
    print(f"R4 complete: {result['development_device_hours']:.3f} CPU hours; cumulative "
          f"{result['cumulative_development_hours']:.3f}", flush=True)


def run_verify(args):
    config, dev, budget, manifest, rows, r3 = load_inputs(args.config)
    run_path = args.output_dir / "run.json"
    result = json.loads(run_path.read_text())
    current = provenance(args.config, config, Path(config["development_run"]))
    if result["status"] != "complete" or any(result[k] != v for k, v in current.items()) or result["config"] != config:
        raise ValueError("R4 run is incomplete or its contract, R3 input or code changed")
    purge_dir = args.output_dir / "purge"
    if digest(purge_dir / "predictions.jsonl") != result["purge_predictions_sha256"]:
        raise ValueError("Purged predictions changed")
    torch.set_num_threads(dev["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    minimum = manifest["config"]["scale_min_training_rate_pairs"]
    years = dev["development_years"]
    ctx = {"config": dev, "transforms": {}, "folds": {y: purged_fold_data(manifest, rows, y, minimum) for y in years}}
    purged = r3_predictions(purge_dir)
    for fit in result["purge_fits"]:
        model, pre, transform = load_neural(ctx, fit)
        heldout = ctx["folds"][fit["year"]]["part"]["heldout"]
        records = purged[(fit["variant"], fit["configuration_index"], fit["year"])][fit["seed"]]
        rates, games = predict_rates(model, pre, transform, heldout)
        if ([r["example_id"] for r in records] != [r["example_id"] for r in heldout]
                or not np.array_equal(rates, [r["rates"] for r in records])
                or not np.array_equal(games, [r["games"] for r in records])
                or score(heldout, rates, games, ctx["folds"][fit["year"]]["scales"]) != fit["metrics"]):
            raise ValueError(f"Purged {fit['variant']} {fit['year']} s{fit['seed']}: predictions or scores differ")
    encoders = {item["checkpoint_sha256"] for item in result["purge_pretraining"]}
    for item in result["purge_pretraining"]:
        if digest(item["checkpoint"]) != item["checkpoint_sha256"]:
            raise ValueError(f"Purged pretraining checkpoint changed: {item['checkpoint']}")
    if any(f["kind"] == "rates_pretrained" and not {f["pretraining_checkpoint_sha256"], f["inner_pretraining_checkpoint_sha256"]} <= encoders
           for f in result["purge_fits"]):
        raise ValueError("A purged fine-tune does not link to a recorded pretraining checkpoint")
    analysis = report(config, dev, manifest, rows, r3, r3_predictions(Path(config["development_run"]).parent), purged,
                      {y: ctx["folds"][y]["scales"]["all_accepted"]["outer"] for y in years},
                      original_forecasts(config, rows))
    if json.loads(json.dumps(analysis)) != json.loads((args.output_dir / "report.json").read_text()) or \
            digest(args.output_dir / "report.json") != result["report_sha256"]:
        raise ValueError("Recomputed report differs")
    write_json(args.output_dir / "verification.json", {
        "created_at": datetime.now(timezone.utc).isoformat(), "run_sha256": digest(run_path),
        "report_sha256": result["report_sha256"], "purged_fits_verified": len(result["purge_fits"]),
        "purged_pretraining_checkpoints_verified": len(result["purge_pretraining"]),
        "report_reproduced": True, "elapsed_seconds": time.perf_counter() - started, "test_2025_evaluated": False})
    print(f"Verified {len(result['purge_fits'])} purged fits and the full R4 report", flush=True)


def fmt(value, digits=4):
    return "—" if value is None else f"{value:.{digits}f}"


def write_summary(path, analysis):
    lines = ["# R4 rate robustness and original-forecast comparison", "", "2025 was not evaluated. Intervals are 95% "
             "paired cluster-bootstrap percentiles conditional on selected configurations.", "",
             f"Development champion: **{analysis['selection_record']['champion']}**.", "",
             "## Paired differences (model minus reference, S)", "",
             "| Comparison | Difference | Athlete 95% | Destination 95% |", "| --- | ---: | --- | --- |"]
    for name, item in analysis["paired"]["comparisons"].items():
        a, d = item["all"]["athlete"], item["all"]["destination"]
        lines.append(f"| {name} | {a['difference']:+.4f} | [{a['interval_95_percentile'][0]:+.4f}, {a['interval_95_percentile'][1]:+.4f}] | "
                     f"[{d['interval_95_percentile'][0]:+.4f}, {d['interval_95_percentile'][1]:+.4f}] |")
    lines += ["", "## Athlete purge", "", "| Variant | Purged 2023 | Purged 2024 | Unpurged 2023 | Unpurged 2024 | Purged − unpurged (frozen scales) |",
              "| --- | ---: | ---: | ---: | ---: | --- |"]
    for v, item in analysis["athlete_purge"]["models"].items():
        a = item["purged_minus_unpurged"]["athlete"]
        lines.append(f"| {v} | {fmt(item['purged_scales_score']['2023'])} | {fmt(item['purged_scales_score']['2024'])} | "
                     f"{fmt(item['unpurged_score']['2023'])} | {fmt(item['unpurged_score']['2024'])} | "
                     f"{a['difference']:+.4f} [{a['interval_95_percentile'][0]:+.4f}, {a['interval_95_percentile'][1]:+.4f}] |")
    lines += ["", "## Original forecasts", "", "| Comparison | Rates (S) | Athlete 95% | Totals (normalized yards) | Athlete 95% |",
              "| --- | ---: | --- | ---: | --- |"]
    for name, item in analysis["original_comparison"]["paired"].items():
        r, t = item["rates"]["athlete"], item["totals_normalized_yards"]["athlete"]
        lines.append(f"| {name} | {r['difference']:+.4f} | [{r['interval_95_percentile'][0]:+.4f}, {r['interval_95_percentile'][1]:+.4f}] | "
                     f"{t['difference']:+.4f} | [{t['interval_95_percentile'][0]:+.4f}, {t['interval_95_percentile'][1]:+.4f}] |")
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "verify"))
    parser.add_argument("--config", type=Path, default=Path("config/regular_season_rates_r4.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/regular_season_rates/r4"))
    parser.add_argument("--prior-failed-run", type=Path, help="Failed R4 run whose compute carries forward")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        (run if args.mode == "run" else run_verify)(args)


if __name__ == "__main__":
    main()
