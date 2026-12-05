"""R5 v2: player-only models plus destination-context comparisons. Stage 4 uses check/rehearse/verify only."""

import argparse
import json
import math
import pickle
import platform
import time
from pathlib import Path

import numpy as np
import sklearn
import torch
from threadpoolctl import threadpool_limits

import rate_models as models
import run_rates as rates
from phase2_models import digest, player_state
from run_phase5 import grouped_interval
from run_rates_gru_tuning import train

CONFIG = Path("config/regular_season_rates_final_v2.json")
MODELS = {"primary": [0, 1, 2], "secondary": [0], "gru_destination": [0, 1, 2],
          "tree_destination": [0], "persistence": [0]}
NEURAL_MODELS = ("primary", "gru_destination")
TREE_MODELS = ("secondary", "tree_destination")
RECIPES = {
    "primary": {"context": False, "fine": "fine_tuning", "pre": "pretraining"},
    "gru_destination": {"context": True, "fine": "destination_fine_tuning", "pre": "destination_pretraining"},
    "secondary": {"context": False, "fine": "tree"},
    "tree_destination": {"context": True, "fine": "destination_tree"}}

LABEL_FIELDS = {"targets", "target_mask", "totals", "totals_mask", "numerator_disagreement"}


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def read_rows(path):
    with Path(path).open() as stream:
        rows = [json.loads(line) for line in stream]
    if len({r["example_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate example IDs")
    return rows


def verify_pins(pins):
    for path, expected in pins.items():
        if digest(path) != expected:
            raise ValueError(f"Frozen input changed: {path}")


def require_release(release, action):
    if not release:
        raise ValueError(f"{action} requires explicit release of the 2025 seal; Stage 4 permits rehearsal only")


def ceiling_mean(values):
    if not values or any(type(x) is not int or x <= 0 for x in values):
        raise ValueError("Durations must be positive integers")
    return math.ceil(sum(values) / len(values))


def duration_evidence(r3, tuning):
    result = {}
    for prefix, base_index, tuned_index, context in (("", 2, 8, "player"), ("destination_", 1, 7, "destination")):
        for name in ("pretraining", "fine_tuning", "tree_iterations"):
            result[prefix + name] = {}
        for seed in (0, 1, 2):
            pre = [r for r in r3["pretraining"] if r["family"] == "gru"
                   and r["configuration_index"] == base_index and r["seed"] == seed]
            fine = [r for r in tuning["fits"] if r["variant"] == "gru_pretrained_h3_" + context
                    and r["configuration_index"] == tuned_index and r["seed"] == seed]
            tree = [r for r in r3["fits"] if r["variant"] == "boosted_tree_h3_" + context
                    and r["configuration_index"] == base_index and r["seed"] == seed]
            if ({(r["year"], r["internal"]) for r in pre} != {(y, i) for y in (2023, 2024) for i in (True, False)}
                    or len(pre) != 4 or len(fine) != 2 or len(tree) != 2
                    or {r["year"] for r in fine} != {2023, 2024} or {r["year"] for r in tree} != {2023, 2024}):
                raise ValueError("Incomplete or duplicate duration evidence")
            for name, records in (("pretraining", pre), ("fine_tuning", fine), ("tree_iterations", tree)):
                result[prefix + name][str(seed)] = ceiling_mean([r["duration"] for r in records])
    return result


def load_inputs(config_path):
    config = read_json(config_path)
    if config["status"] != "frozen" or config["model_seeds"] != MODELS or config["test_year"] != 2025:
        raise ValueError("Requires the frozen R5 contract")
    verify_pins(config["pinned_inputs"])
    manifest, rows = models.load_dataset(config["dataset_dir"], "regular-season-rates-v2")
    if any(r["outcome_year"] >= 2025 or r["outcome_label_reserved"] for r in rows.values()):
        raise ValueError("Reserved outcomes reached training loader")
    versions = {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__, "sklearn": sklearn.__version__}
    if versions != config["versions"]:
        raise ValueError("Active environment differs from the frozen locked environment")
    evidence = duration_evidence(read_json(config["development_run"]), read_json(config["tuning_run"]))
    if evidence != config["durations"]:
        raise ValueError("Durations disagree with frozen development evidence")
    return config, manifest, rows


def training_parts(manifest, rows, year):
    if year not in (2024, 2025):
        raise ValueError("Only the declared development rehearsal or final boundary is allowed")
    fold = manifest["folds"][str(year)]
    transfer = models.partition(rows, fold, "transfer_train", year)
    corpus = models.partition(rows, fold, "pretraining", year)
    if (any(r["cohort"] != "transfer" or r["outcome_year"] < 2021 for r in transfer)
            or any(r["cohort"] != "same_school" or r["outcome_year"] < 2014 for r in corpus)):
        raise ValueError("Invalid frozen training cohort")
    return transfer, corpus


def reserved_inputs(config, manifest):
    """Read only hash-pinned, redacted rows; accept only the audited history-field changes."""
    overlay = read_rows(Path(config["reserved_history_dir"]) / "flat.jsonl")
    original = [r for r in read_rows(Path(config["dataset_dir"]) / "flat.jsonl") if r["outcome_label_reserved"]]
    expected = manifest["folds"]["2025"]["partitions"]["heldout"]
    old = {r["example_id"]: r for r in original}
    new = {r["example_id"]: r for r in overlay}
    if len(expected) != 592 or set(old) != set(expected) or set(new) != set(expected):
        raise ValueError("Reserved cohort must contain exactly the original 592 IDs")
    for key, row in new.items():
        models.validate_row(row, 14)
        if (row["outcome_year"] != 2025 or row["cohort"] != "transfer" or not row["outcome_label_reserved"]
                or any(row["target_mask"] + row["totals_mask"]) or any(x is not None for x in row["targets"] + row["totals"])):
            raise ValueError("Reserved inputs must have entirely masked outcomes")
        if {k: v for k, v in row.items() if k not in ("history", "history_mask")} != {
                k: v for k, v in old[key].items() if k not in ("history", "history_mask")}:
            raise ValueError("History overlay changed identity or non-history fields")
        if any(mask and (not row["history_mask"][i] or row["history"][i] != value)
               for i, (value, mask) in enumerate(zip(old[key]["history"], old[key]["history_mask"]))):
            raise ValueError("History overlay changed an accepted value")
    return [new[key] for key in expected]


def training_transforms(transfer, corpus):
    return {name: (models.RatePreprocessor().fit(corpus if name in NEURAL_MODELS else transfer,
                                               transfer, 3, recipe["context"]),
                   models.TargetTransform().fit(corpus if name in NEURAL_MODELS else transfer, "rates", 14))
            for name, recipe in RECIPES.items()}


def fit_bundle(config, transfer, corpus, output, deadline):
    """Fresh fixed-duration fits; pretraining is always player-only, including destination GRU."""
    budget = read_json(config["budget_contract"])["compute_budget"]
    transforms = training_transforms(transfer, corpus)
    fits = []
    for name in NEURAL_MODELS:
        recipe = RECIPES[name]
        pre, target = transforms[name]
        encoder_pre = models.RatePreprocessor().fit(corpus, transfer, 3, False)
        for seed in MODELS[name]:
            pre_settings = config[recipe["pre"] + "_settings"]
            fine_settings = config[recipe["fine"] + "_settings"]
            pretrained, pre_record = train(pre_settings, encoder_pre, target, corpus, seed,
                                           config["durations"][recipe["pre"]][str(seed)], budget,
                                           [0.5, 0.5, 0.1], deadline=deadline)
            pre_path = output / f"{name}_encoder_s{seed}.pt"
            torch.save({"state_dict": pretrained.state_dict(), "settings": pre_settings,
                        "preprocessing": encoder_pre.metadata(), "targets": target.metadata(), "training": pre_record}, pre_path)
            model, record = train(fine_settings, pre, target, transfer, seed,
                                  config["durations"][recipe["fine"]][str(seed)], budget, [0.5, 0.5, 0.1],
                                  deadline=deadline, initial_player_state=player_state(pretrained))
            path = output / f"{name}_s{seed}.pt"
            torch.save({"state_dict": model.state_dict(), "settings": fine_settings, "preprocessing": pre.metadata(),
                        "targets": target.metadata(), "training": record}, path)
            fits.append({"model": name, "seed": seed, "checkpoint": str(path), "sha256": digest(path),
                         "pretraining_checkpoint": str(pre_path), "pretraining_sha256": digest(pre_path),
                         "pretraining": pre_record, "training": record})
    for name in TREE_MODELS:
        if time.perf_counter() >= deadline:
            raise RuntimeError("Compute budget exhausted before tree fit")
        recipe = RECIPES[name]
        pre, target = transforms[name]
        duration_key = "destination_tree_iterations" if recipe["context"] else "tree_iterations"
        trees = models.fit_tabular("boosted_tree", config[recipe["fine"] + "_settings"], pre, target, transfer,
                                   0, config["durations"][duration_key]["0"])
        path = output / f"{name}_s0.pkl"
        with path.open("xb") as stream:
            pickle.dump(trees, stream)
        fits.append({"model": name, "seed": 0, "checkpoint": str(path), "sha256": digest(path)})
    return fits, {name: (pre.metadata(), target.metadata()) for name, (pre, target) in transforms.items()}


def restore_transforms(metadata):
    pre_meta, target_meta = metadata
    pre = models.RatePreprocessor()
    for key, value in pre_meta.items():
        setattr(pre, key, np.array(value) if key in ("mean", "scale", "destination_mean", "destination_scale")
                and value is not None else value)
    target = models.TargetTransform()
    for key, value in target_meta.items():
        setattr(target, key, np.array(value) if key in ("mean", "scale") else value)
    return pre, target


def bundle_predictions(config, run, transfer, heldout):
    result = []
    for fit in run["fits"]:
        if digest(fit["checkpoint"]) != fit["sha256"]:
            raise ValueError("Checkpoint hash mismatch")
        pre, target = restore_transforms(run["transforms"][fit["model"]])
        if fit["model"] in NEURAL_MODELS:
            if digest(fit["pretraining_checkpoint"]) != fit["pretraining_sha256"]:
                raise ValueError("Pretraining checkpoint hash mismatch")
            saved = torch.load(fit["checkpoint"], weights_only=True)
            if saved["preprocessing"] != pre.metadata() or saved["targets"] != target.metadata():
                raise ValueError("Checkpoint transform mismatch")
            model = models.build_network(config[RECIPES[fit["model"]]["fine"] + "_settings"], pre.features(heldout), "gru")
            model.load_state_dict(saved["state_dict"])
            predicted_rates, games = models.predict_rates(model, pre, target, heldout)
        else:
            # Pickle is loaded only after its locally produced checkpoint hash is verified.
            with Path(fit["checkpoint"]).open("rb") as stream:
                trees = pickle.load(stream)
            predicted_rates, games = models.predict_tabular(trees, pre, target, heldout)
        result.extend(prediction_records(fit["model"], fit["seed"], heldout, predicted_rates, games))
    predicted_rates, games, _ = models.persistence(transfer, heldout)
    result.extend(prediction_records("persistence", 0, heldout, predicted_rates, games))
    return result


def prediction_records(name, seed, rows, predicted_rates, games):
    if (predicted_rates.shape != (len(rows), 2) or games.shape != (len(rows),)
            or not np.isfinite(predicted_rates).all() or not np.isfinite(games).all()
            or np.any(predicted_rates[:, 0] < 0) or np.any(games < 0) or np.any(games > 14)):
        raise ValueError("Invalid predictions")
    return [{"example_id": row["example_id"], "model": name, "seed": seed,
             "rates": predicted_rates[i].tolist(), "games": float(games[i])} for i, row in enumerate(rows)]


def aligned_predictions(records, rows):
    expected = {(name, seed, row["example_id"]) for name, seeds in MODELS.items() for seed in seeds for row in rows}
    keyed = {(r["model"], r["seed"], r["example_id"]): r for r in records}
    if len(keyed) != len(records) or set(keyed) != expected:
        raise ValueError("Predictions must cover every declared model/seed/ID exactly once")
    result = {}
    for name, seeds in MODELS.items():
        result[name] = []
        for seed in seeds:
            selected = [keyed[(name, seed, row["example_id"])] for row in rows]
            predicted_rates = np.array([r["rates"] for r in selected])
            games = np.array([r["games"] for r in selected])
            prediction_records(name, seed, rows, predicted_rates, games)
            result[name].append((predicted_rates, games))
    return result


def report(rows, records, scales, repetitions=1000):
    predictions = aligned_predictions(records, rows)
    result = {"coverage": rates.coverage(rows), "models": {}, "paired_primary_minus_secondary": {},
              "history_gp_depth": {str(depth): rates.coverage([r for r in rows if sum(r["history_mask"][2::5]) == depth])
                                   for depth in range(4)},
              "aggregation": "Mean of seed errors; no prediction ensemble. Intervals condition on selected models."}
    pair_indices = [i for i, row in enumerate(rows) if models.rate_pair(row)]
    pairs = [rows[i] for i in pair_indices]
    positions = models.position_indices(pairs)
    truth = np.array([r["targets"][:2] for r in pairs])
    errors = {}
    for name, seeds in predictions.items():
        per_seed = [models.rate_metrics(rows, predicted_rates, games, np.array(scales["all_accepted"]))
                    for predicted_rates, games in seeds]
        scores = [s["primary_rate_score"] for s in per_seed]
        errors[name] = np.mean([np.abs(p[pair_indices] - truth) / np.array(scales["all_accepted"])[positions]
                                for p, _ in seeds], axis=(0, 2))
        observed_gp = [i for i, r in enumerate(rows) if r["target_mask"][2]]
        sensitivities = {}
        slices = [
                ("excluding_numerator_disagreement", [i for i in pair_indices if not rows[i]["numerator_disagreement"]],
                 scales["excluding_numerator_disagreement"]),
                ("at_least_one_history_gp", [i for i in pair_indices if any(rows[i]["history_mask"][2::5])], scales["all_accepted"]),
                ("all_three_history_gp", [i for i in pair_indices if all(rows[i]["history_mask"][2::5])], scales["all_accepted"])]
        if all("verification_tier" in row for row in rows):
            slices += [("source_" + tier, [i for i in pair_indices if rows[i]["verification_tier"] == tier],
                        scales["all_accepted"]) for tier in sorted({r["verification_tier"] for r in rows})]
        for label, indices, scale in slices:
            subset = [rows[i] for i in indices]
            supported = {r["position"] for r in subset} == set(models.POSITIONS)
            sensitivities[label] = {"n": len(indices), "by_position": {p: sum(r["position"] == p for r in subset)
                                                                                  for p in models.POSITIONS},
                                    "score": float(np.mean([models.rate_metrics(subset, p[indices], g[indices], np.array(scale))[
                                        "primary_rate_score"] for p, g in seeds])) if supported else None,
                                    "all_positions_supported": supported}
        result["models"][name] = {"seed_metrics": per_seed, "mean_seed_score": float(np.mean(scores)),
                                  "seed_score_sd_ddof0": float(np.std(scores)), "sensitivity": sensitivities,
                                  "gp_secondary_mae": float(np.mean([np.abs(g[observed_gp] - np.array([
                                      rows[i]["targets"][2] for i in observed_gp])).mean() for _, g in seeds])) if observed_gp else None}
    for grouping in ("athlete", "destination"):
        result["paired_primary_minus_secondary"][grouping] = grouped_interval(
            {0: {"rows": pairs}}, {0: errors["secondary"]}, {0: errors["primary"]}, repetitions, grouping)
    result["destination_minus_player"] = {}
    for name, reference in (("gru_destination", "primary"), ("tree_destination", "secondary")):
        result["destination_minus_player"][name] = {
            grouping: grouped_interval({0: {"rows": pairs}}, {0: errors[reference]}, {0: errors[name]}, repetitions, grouping)
            for grouping in ("athlete", "destination")}
    return result


def join_outcomes(inputs, labels):
    """Exact ID join; outcome-only records cannot replace a feature, position or identity."""
    by_id = {r["example_id"]: r for r in labels}
    if len(by_id) != len(labels) or set(by_id) != {r["example_id"] for r in inputs}:
        raise ValueError("Outcome bundle must cover the exact candidate cohort, including unknowns")
    result = []
    for row in inputs:
        label = by_id[row["example_id"]]
        if set(label) != LABEL_FIELDS | {"example_id", "verification_tier"}:
            raise ValueError("Unexpected outcome fields or missing provenance tier")
        combined = {**row, **{k: label[k] for k in LABEL_FIELDS}, "outcome_label_reserved": False}
        models.validate_row(combined, 14)
        if not isinstance(label["verification_tier"], str) or type(label["numerator_disagreement"]) is not bool:
            raise ValueError("Invalid label tier or disagreement flag")
        if combined["targets"][0] is not None and combined["targets"][0] < 0:
            raise ValueError("Count rate cannot be negative")
        gp = combined["targets"][2]
        if gp is not None and (int(gp) != gp or label["verification_tier"] not in (
                "game_level", "season_minus_verified_postseason", "season_no_postseason")):
            raise ValueError("Observed GP must be integer and supported by an enabled audited tier")
        if gp == 0 and (label["verification_tier"] != "game_level" or any(v not in (None, 0) for v in combined["totals"])):
            raise ValueError("GP=0 requires game-level evidence and zero or unknown production")
        for j in range(2):
            observed = gp is not None and gp > 0 and combined["totals_mask"][j]
            if combined["target_mask"][j] != observed or (observed and not math.isclose(
                    combined["targets"][j], combined["totals"][j] / gp, rel_tol=1e-12, abs_tol=1e-12)):
                raise ValueError("Rate labels must equal accepted regular-season numerator / verified positive GP")
        combined["verification_tier"] = label["verification_tier"]
        result.append(combined)
    return result


def check(config_path):
    config, manifest, rows = load_inputs(config_path)
    transfer, corpus = training_parts(manifest, rows, 2025)
    inputs = reserved_inputs(config, manifest)
    counts = {"transfer_rate_pairs": sum(models.rate_pair(r) for r in transfer),
              "transfer_gp_labels": len(models.supervised(transfer)),
              "pretraining_rate_pairs": sum(models.rate_pair(r) for r in corpus), "reserved_inputs": len(inputs)}
    if counts != config["expected_counts"]:
        raise ValueError("Final corpus counts changed")
    return {"counts": counts, "durations": config["durations"], "test_2025_evaluated": False}


def run_fit(args):
    final = args.command == "refit"
    if final:
        require_release(args.release_test_seal, "Final refit/prediction")
    config, manifest, rows = load_inputs(args.config)
    check(args.config)
    year = 2025 if final else 2024
    transfer, corpus = training_parts(manifest, rows, year)
    heldout = reserved_inputs(config, manifest) if final else models.partition(rows, manifest["folds"]["2024"], "heldout", 2025)
    prior = read_json(args.prior_run) if args.prior_run else read_json(config["prior_run"])
    ledger_key = "cumulative_final_hours" if final else "cumulative_development_hours"
    if args.prior_run and (prior["config_sha256"] != digest(args.config) or prior["phase"] != args.command):
        raise ValueError("Retry ledger must belong to this phase and frozen contract")
    prior_hours = prior.get(ledger_key, 0.0) if final else prior[ledger_key]
    limit = 3 if final else 12
    if prior_hours >= limit:
        raise RuntimeError("Compute budget exhausted")
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    run = {"config_sha256": digest(args.config), "phase": args.command, "status": "running", "year": year,
           "prior_run": str(args.prior_run or config["prior_run"]), "prior_run_sha256": digest(args.prior_run or config["prior_run"]),
           "versions": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__, "sklearn": sklearn.__version__},
           "test_2025_evaluated": False, "test_2025_predictions_generated": False}
    try:
        deadline = started + (limit - prior_hours) * 3600
        run["fits"], run["transforms"] = fit_bundle(config, transfer, corpus, output, deadline)
        run["scales"] = {v: models.evaluation_scales(transfer, variant=v).tolist() for v in rates.VARIANTS}
        run["training"] = {"transfer": rates.corpus_summary(transfer, heldout), "same_school": rates.corpus_summary(corpus, heldout)}
        verify_training_metadata(config, json.loads(json.dumps(run)), transfer, corpus, heldout)
        predictions = bundle_predictions(config, run, transfer, heldout)
        # A second independent checkpoint load must reproduce every serialized prediction exactly.
        if bundle_predictions(config, run, transfer, heldout) != predictions:
            raise ValueError("Checkpoint reload did not reproduce predictions exactly")
        aligned_predictions(predictions, heldout)
        prediction_path = output / "predictions.jsonl"
        with prediction_path.open("x") as stream:
            for record in predictions:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
        run["test_2025_predictions_generated"] = final
        run["predictions_sha256"] = digest(prediction_path)
        run["checkpoint_reload_verified"] = True
        run["test_2025_predictions_generated"] = final
        if not final:
            write_json(output / "report.json", report(heldout, predictions, run["scales"]))
            run["report_sha256"] = digest(output / "report.json")
        if time.perf_counter() > deadline:
            raise RuntimeError("Compute budget exhausted")
        run["status"] = "complete"
    except BaseException as error:
        run["error"] = f"{type(error).__name__}: {error}"
        run["status"] = "failed"
        raise
    finally:
        run["elapsed_hours"] = (time.perf_counter() - started) / 3600
        run[ledger_key] = prior_hours + run["elapsed_hours"]
        write_json(output / "run.json", run)
    if final:
        write_json(output / "prediction_seal.json", {"config_sha256": digest(args.config), "run_sha256": digest(output / "run.json"),
                   "predictions_sha256": run["predictions_sha256"], "candidates": len(heldout), "outcomes_joined": False})
    return {"status": run["status"], ledger_key: run[ledger_key], "test_2025_evaluated": False}


def verify(args):
    config, manifest, rows = load_inputs(args.config)
    run = read_json(args.output_dir / "run.json")
    if run["phase"] != "rehearse" or run["year"] != 2024 or run["status"] != "complete" or run["config_sha256"] != digest(args.config):
        raise ValueError("Stage 4 verifier requires a complete 2024 rehearsal under this contract")
    transfer, _ = training_parts(manifest, rows, 2024)
    heldout = models.partition(rows, manifest["folds"]["2024"], "heldout", 2025)
    verify_training_metadata(config, run, transfer, training_parts(manifest, rows, 2024)[1], heldout)
    predictions = bundle_predictions(config, run, transfer, heldout)
    if (digest(args.output_dir / "predictions.jsonl") != run["predictions_sha256"]
            or predictions != read_rows_predictions(args.output_dir / "predictions.jsonl")
            or digest(args.output_dir / "report.json") != run["report_sha256"]
            or report(heldout, predictions, run["scales"]) != read_json(args.output_dir / "report.json")):
        raise ValueError("Rehearsal predictions/report failed reproduction")
    result = {"run_sha256": digest(args.output_dir / "run.json"), "checkpoint_predictions_report_reproduced": True,
              "test_2025_evaluated": False}
    write_json(args.output_dir / "verification.json", result)
    return result



def verify_training_metadata(config, run, transfer, corpus, heldout):
    expected_transforms = {name: [pre.metadata(), target.metadata()]
                           for name, (pre, target) in training_transforms(transfer, corpus).items()}
    expected_scales = {v: models.evaluation_scales(transfer, variant=v).tolist() for v in rates.VARIANTS}
    if run["transforms"] != expected_transforms or run["scales"] != expected_scales or run["training"] != {
            "transfer": rates.corpus_summary(transfer, heldout), "same_school": rates.corpus_summary(corpus, heldout)}:
        raise ValueError("Saved transforms/scales/corpus differ from the permitted training boundary")
    fits = {(f["model"], f["seed"]): f for f in run["fits"]}
    if len(fits) != len(run["fits"]) or set(fits) != {(n, s) for n in RECIPES for s in MODELS[n]}:
        raise ValueError("Unexpected or duplicate fitted models")
    budget = read_json(config["budget_contract"])["compute_budget"]
    for name in NEURAL_MODELS:
        recipe = RECIPES[name]
        for seed in MODELS[name]:
            fit = fits[(name, seed)]
            for key, path, expected_hash, training in (
                    (recipe["fine"], fit["checkpoint"], fit["sha256"], transfer),
                    (recipe["pre"], fit["pretraining_checkpoint"], fit["pretraining_sha256"], corpus)):
                if digest(path) != expected_hash:
                    raise ValueError("Checkpoint hash mismatch")
                saved = torch.load(path, weights_only=True)
                record = saved["training"]
                duration = config["durations"][key][str(seed)]
                expected_pre = (models.RatePreprocessor().fit(corpus, transfer, 3, False).metadata()
                                if key == recipe["pre"] else expected_transforms[name][0])
                if (record["epochs"] != duration or record["best_epoch"] != duration or len(record["curve"]) != duration
                        or record["training_rows"] != len(training) or record["supervised_rows"] != len(models.supervised(training))
                        or record["optimizer_steps"] != duration * math.ceil(len(models.supervised(training)) / budget["batch_size"])
                        or saved["preprocessing"] != expected_pre or saved["targets"] != expected_transforms[name][1]
                        or saved["settings"] != config[key + "_settings"]):
                    raise ValueError("Checkpoint training/settings do not match the frozen recipe")
    for name in TREE_MODELS:
        fit = fits[(name, 0)]
        if digest(fit["checkpoint"]) != fit["sha256"]:
            raise ValueError("Tree checkpoint hash mismatch")
        with Path(fit["checkpoint"]).open("rb") as stream:
            trees = pickle.load(stream)
        recipe = RECIPES[name]
        duration_key = "destination_tree_iterations" if recipe["context"] else "tree_iterations"
        if any(t.get_params()[k] != v for t in trees for k, v in {
                **config[recipe["fine"] + "_settings"], "max_iter": config["durations"][duration_key]["0"],
                "random_state": 0, "early_stopping": False}.items()):
            raise ValueError("Tree settings differ from the frozen recipe")


def read_rows_predictions(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream]


def evaluate(args):
    require_release(args.release_test_seal, "Outcome evaluation")
    config, manifest, _ = load_inputs(args.config)
    seal = read_json(args.output_dir / "prediction_seal.json")
    run = read_json(args.output_dir / "run.json")
    if (seal["config_sha256"] != digest(args.config) or seal["run_sha256"] != digest(args.output_dir / "run.json")
            or seal["predictions_sha256"] != digest(args.output_dir / "predictions.jsonl") or seal["outcomes_joined"] is not False
            or seal["candidates"] != 592 or run["year"] != 2025
            or run["phase"] != "refit" or run["status"] != "complete" or not run["checkpoint_reload_verified"]
            or not run["test_2025_predictions_generated"] or run["test_2025_evaluated"] is not False):
        raise ValueError("Requires immutable, verified final predictions sealed before label access")
    if not args.outcome_audit:
        raise ValueError("A separately accepted outcome audit is required")
    audit = read_json(args.outcome_audit)
    if (audit["protocol_sha256"] != digest(args.config) or audit["acceptance_sha256"] != digest("config/participation_acceptance.json")
            or set(audit["gates"]) != set(config["required_outcome_gates"]) or not all(v is True for v in audit["gates"].values())
            or audit["waivers"] or audit["outcomes_used_for_model_selection"] is not False):
        raise ValueError("Outcome audit gates failed; historical waivers cannot extend to 2025")
    verify_pins(audit["evidence_sha256"])
    if not audit["evidence_sha256"] or digest(audit["labels_path"]) != audit["labels_sha256"]:
        raise ValueError("Outcome audit must bind labels and independent evidence")
    remaining = (3 - run["cumulative_final_hours"]) * 3600
    if remaining <= 0:
        raise RuntimeError("Final compute budget exhausted")
    # Exclusive marker persists even after an error: never silently rescore a failed attempt.
    write_json(args.output_dir / "evaluation_started.json", {"outcome_audit_sha256": digest(args.outcome_audit),
               "prediction_seal_sha256": digest(args.output_dir / "prediction_seal.json")})
    started = time.perf_counter()
    succeeded = False
    try:
        inputs = reserved_inputs(config, manifest)
        labels = read_rows(audit["labels_path"])
        rows = join_outcomes(inputs, labels)
        result = report(rows, read_rows_predictions(args.output_dir / "predictions.jsonl"), run["scales"])
        result["source_coverage"] = {tier: rates.coverage([r for r in rows if r["verification_tier"] == tier])
                                     for tier in sorted({r["verification_tier"] for r in rows})}
        result["outcome_audit_sha256"] = digest(args.outcome_audit)
        result["prediction_seal_sha256"] = digest(args.output_dir / "prediction_seal.json")
        if time.perf_counter() - started > remaining:
            raise RuntimeError("Final compute budget exhausted")
        write_json(args.output_dir / "test_report.json", result)
        succeeded = True
    finally:
        write_json(args.output_dir / "evaluation_ledger.json", {"elapsed_hours": (time.perf_counter() - started) / 3600,
                   "cumulative_final_hours": run["cumulative_final_hours"] + (time.perf_counter() - started) / 3600,
                   "test_2025_outcomes_accessed": True, "test_2025_evaluated": succeeded,
                   "status": "complete" if succeeded else "failed"})
    return {"status": "complete", "test_report_sha256": digest(args.output_dir / "test_report.json")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "rehearse", "verify", "refit", "evaluate"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--prior-run", type=Path, help="Chain every failed/retried fit attempt into its phase budget")
    parser.add_argument("--release-test-seal", action="store_true")
    parser.add_argument("--outcome-audit", type=Path)
    args = parser.parse_args()
    if args.command != "check" and args.output_dir is None:
        parser.error("--output-dir is required")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        result = {"check": lambda: check(args.config), "rehearse": lambda: run_fit(args), "refit": lambda: run_fit(args),
                  "verify": lambda: verify(args), "evaluate": lambda: evaluate(args)}[args.command]()
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
