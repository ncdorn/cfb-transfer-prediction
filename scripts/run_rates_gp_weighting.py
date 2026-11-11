"""GP-weighted rate training (pre-R5) under config/regular_season_rates_gp_weighting.json.

`run` refits every R3-selected rate-output variant (except persistence and the totals controls) at its R3
configuration under uniform, sqrt(G) and G row weights on the count/G and yards/G loss terms, then writes a
deterministic report: per-weighting scores, paired grouped intervals, sensitivity slices, the uniform-refit
reproduction check against R3, and the pre-declared decision. `verify` reloads every checkpoint and recomputes
the report from saved predictions. R3's fitting modules are imported unchanged, so R3 and R4 still verify.
2025 is never touched.
"""

import argparse
import json
import math
import pickle
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from torch import nn

from phase2_models import POSITIONS, digest, network_optimizer, player_state
from rate_models import (RatePreprocessor, TargetTransform, build_network, evaluation_scales, load_dataset,
                         predict_rates, predict_tabular, rate_metrics, rate_pair, supervised, tree_duration)
from run_rates import (KIND_SUFFIX, VARIANTS, corpus_summary, fold_data, mean_by_position, neural_transforms,
                       save_predictions, score, tabular_transforms, variant_name, write_json)
from run_rates_r4 import intervals, normalized, r3_predictions, seed_arrays, slice_score

HERE = Path(__file__)
SCRIPTS = [HERE] + [HERE.with_name(n) for n in ("run_rates.py", "rate_models.py", "phase2_models.py",
                                                 "run_rates_r4.py", "run_phase5.py")]
R3_SCRIPTS = ("run_rates.py", "rate_models.py", "phase2_models.py")
WEIGHTINGS = ("uniform", "sqrt_gp", "gp")
WEIGHT_FUNCTIONS = {"uniform": lambda g: 1.0, "sqrt_gp": math.sqrt, "gp": float}


# ---------- weights and weighted fitting ----------

def row_weights(rows, weighting):
    """Rate-loss row weights: f(G) / mean f(G) over each position's complete rate pairs; 0 off rate pairs."""
    if weighting not in WEIGHT_FUNCTIONS:
        raise ValueError(f"Unknown weighting: {weighting}")
    for r in rows:
        if any(r["target_mask"][:2]) and not rate_pair(r):
            raise ValueError(f"{r['example_id']}: partial rate pair")
        if rate_pair(r) and not (r["target_mask"][2] and r["targets"][2] >= 1):
            raise ValueError(f"{r['example_id']}: rate pair without a positive GP label")
    weights = np.zeros(len(rows))
    for position in POSITIONS:
        index = [i for i, r in enumerate(rows) if r["position"] == position and rate_pair(r)]
        if not index:
            raise ValueError(f"No training rate pairs for {position}")
        raw = np.array([WEIGHT_FUNCTIONS[weighting](rows[i]["targets"][2]) for i in index], dtype=float)
        weights[index] = raw / raw.mean()
    return weights


def gp_weighted_huber(prediction, target, mask, target_weights, weights, delta=1.0):
    """R3 masked Huber with each rate term a mean of row weight x Huber over observed rows; GP term unweighted."""
    if not mask.any():
        raise ValueError("Training batch has no observed targets")
    loss = nn.functional.huber_loss(prediction, target, reduction="none", delta=delta)
    total = prediction.new_zeros(())
    for j, weight in enumerate(target_weights):
        if mask[:, j].any():
            terms = loss[mask[:, j], j]
            if j < 2:
                terms = terms * weights[mask[:, j]]
            total = total + weight * terms.mean()
    return total


def train_weighted(weighting, settings, pre, transform, training, seed, epochs, budget, target_weights, family="mlp",
                   validation=None, scales=None, patience=None, deadline=None, initial_player_state=None, delta=1.0):
    """rate_models.train with GP row weights on the rate terms; validation uses the unweighted rate score."""
    rows = supervised(training)
    if not rows:
        raise ValueError("No supervised rows")
    weights = torch.from_numpy(row_weights(rows, weighting).astype(np.float32))
    torch.manual_seed(seed)
    features = {k: torch.from_numpy(v) for k, v in pre.features(rows).items()}
    model = build_network(settings, features, family)
    if initial_player_state is not None:
        if set(initial_player_state) != set(player_state(model)):
            raise ValueError("Pretraining state must contain exactly the player encoder and missing-history weights")
        model.load_state_dict({**model.state_dict(), **initial_player_state})
    parameters = sum(p.numel() for p in model.parameters())
    if parameters > budget["max_parameters_per_model"]:
        raise ValueError(f"Model has {parameters} parameters; cap is {budget['max_parameters_per_model']}")
    optimizer = network_optimizer(model, settings)
    values, masks = transform.targets(rows)
    y, mask = torch.from_numpy(values), torch.from_numpy(masks)
    generator = torch.Generator().manual_seed(seed)
    curve, best_epoch, best_score, started = [], 0, math.inf, time.perf_counter()
    for epoch in range(1, epochs + 1):
        if deadline is not None and time.perf_counter() >= deadline:
            raise RuntimeError("Compute budget exhausted")
        model.train()
        total, batches = 0.0, 0
        for indices in torch.randperm(len(rows), generator=generator).split(budget["batch_size"]):
            optimizer.zero_grad()
            loss = gp_weighted_huber(model({k: v[indices] for k, v in features.items()}), y[indices], mask[indices],
                                     target_weights, weights[indices], delta)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            loss.backward()
            optimizer.step()
            total, batches = total + float(loss.detach()), batches + 1
        record = {"epoch": epoch, "weighted_huber": total / batches}
        if validation is not None:
            rates, games = predict_rates(model, pre, transform, validation)
            record["validation_rate_score"] = rate_metrics(validation, rates, games, scales)["primary_rate_score"]
            if record["validation_rate_score"] < best_score:
                best_epoch, best_score = epoch, record["validation_rate_score"]
        curve.append(record)
        if validation is not None and epoch - best_epoch >= patience:
            break
    return model, {"parameters": parameters, "epochs": len(curve),
                   "best_epoch": best_epoch if validation is not None else epochs,
                   "optimizer_steps": len(curve) * math.ceil(len(rows) / budget["batch_size"]),
                   "supervised_rows": len(rows), "training_rows": len(training),
                   "weight_range": [float(weights.min()), float(weights.max())],
                   "seconds": time.perf_counter() - started, "curve": curve}


def fit_tabular_weighted(weighting, family, settings, pre, transform, training, seed, iterations):
    """rate_models.fit_tabular with sample_weight on the rate regressors; the GP regressor is unweighted."""
    x = pre.tabular(training)
    y, masks = transform.targets(training)
    weights = row_weights(training, weighting)
    models = []
    for j in range(3):
        if not masks[:, j].any():
            raise ValueError(f"No observed training rows for target {j}")
        model = (Ridge(**settings) if family == "ridge" else HistGradientBoostingRegressor(
            **settings, max_iter=iterations, early_stopping=False, random_state=seed))
        sample_weight = weights[masks[:, j]] if j < 2 else None
        models.append(model.fit(x[masks[:, j]], y[masks[:, j], j], sample_weight=sample_weight))
    return models


def tabular_fit(ctx, weighting, variant, family, history, context, index, settings, year, seed):
    config, fold = ctx["config"], ctx["folds"][year]
    part = fold["part"]
    inner_pre, inner_transform = tabular_transforms(ctx, year, True, history, context)
    pre, transform = tabular_transforms(ctx, year, False, history, context)
    inner_log, duration = None, None
    if family == "boosted_tree":
        inner = fit_tabular_weighted(weighting, family, settings, inner_pre, inner_transform,
                                     part["internal_transfer_train"], seed, config["tabular"]["tree_max_iterations"])
        duration, curve = tree_duration(inner, inner_pre, inner_transform, part["internal_transfer_validation"],
                                        fold["scales"]["all_accepted"]["inner"])
        inner_log = {"best_iteration": duration, "curve": curve}
    models = fit_tabular_weighted(weighting, family, settings, pre, transform, part["transfer_train"], seed, duration)
    rates, games = predict_tabular(models, pre, transform, part["heldout"])
    path = ctx["checkpoints"] / f"{variant}_{weighting}_c{index}_{year}_s{seed}.pkl"
    with path.open("wb") as stream:
        pickle.dump({"models": models, "settings": settings, "duration": duration, "weighting": weighting}, stream)
    save_predictions(ctx["stream"], key(variant, weighting), index, seed, year, part["heldout"], rates, games)
    return {"variant": variant, "weighting": weighting, "kind": family, "family": family, "history": history,
            "context": context, "configuration_index": index, "settings": settings, "year": year, "seed": seed,
            "duration": duration, "inner_training": inner_log, "metrics": score(part["heldout"], rates, games, fold["scales"]),
            "checkpoint": str(path), "checkpoint_sha256": digest(path)}


def pretrain(ctx, weighting, family, index, settings, year, internal, seed):
    """run_rates.pretrain with GP-weighted selector and refit losses."""
    config, budget = ctx["config"], ctx["budget"]
    part, prefix = ctx["folds"][year]["part"], "internal_" if internal else ""
    training, validation = part[prefix + "pretraining_duration_train"], part[prefix + "pretraining_duration_validation"]
    corpus, weights, delta = part[prefix + "pretraining"], config["loss"]["target_weights"], config["loss"]["delta"]
    selector_pre = RatePreprocessor().fit(training, [], 3, False)
    selector_transform = TargetTransform().fit(training, "rates", config["games_max"])
    scales = evaluation_scales(training, ctx["minimum"])
    _, selector_log = train_weighted(weighting, settings, selector_pre, selector_transform, training, seed,
                                     budget["max_pretraining_epochs"], budget, weights, family, validation, scales,
                                     config["early_stopping_patience"], ctx["deadline"], delta=delta)
    duration = selector_log["best_epoch"]
    pre, transform = neural_transforms(ctx, year, internal, 3, False, "rates")
    model, refit_log = train_weighted(weighting, settings, pre, transform, corpus, seed, duration, budget, weights,
                                      family, deadline=ctx["deadline"], delta=delta)
    name = f"{family}_{weighting}_c{index}_{year}_{'internal' if internal else 'outer'}_s{seed}"
    path = ctx["pretraining_dir"] / f"{name}.pt"
    torch.save({"state_dict": model.state_dict(), "settings": settings, "family": family, "duration": duration,
                "weighting": weighting, "preprocessing": pre.metadata(), "targets": transform.metadata()}, path)
    heldout = part["heldout"]
    return player_state(model), {
        "family": family, "weighting": weighting, "configuration_index": index, "settings": settings, "year": year,
        "internal": internal, "seed": seed, "boundary_exclusive": year - int(internal), "duration": duration,
        "selector_training": selector_log, "refit_training": refit_log, "selector_rate_scales_ddof0": scales.tolist(),
        "duration_train": corpus_summary(training, heldout), "duration_validation": corpus_summary(validation, heldout),
        "corpus": corpus_summary(corpus, heldout), "checkpoint": str(path), "checkpoint_sha256": digest(path)}


def neural_fit(ctx, weighting, variant, kind, family, history, context, index, settings, year, seed, sources=None):
    """run_rates.neural_fit (rates only) with GP-weighted inner and outer losses."""
    config, budget, fold = ctx["config"], ctx["budget"], ctx["folds"][year]
    part, weights, delta = fold["part"], config["loss"]["target_weights"], config["loss"]["delta"]
    inner_pre, inner_transform = neural_transforms(ctx, year, True, history, context, "rates")
    pre, transform = neural_transforms(ctx, year, False, history, context, "rates")
    inner_state, outer_state = (sources["inner"][0], sources["outer"][0]) if sources else (None, None)
    _, inner_log = train_weighted(weighting, settings, inner_pre, inner_transform, part["internal_transfer_train"], seed,
                                  budget["max_transfer_epochs"], budget, weights, family,
                                  part["internal_transfer_validation"], fold["scales"]["all_accepted"]["inner"],
                                  config["early_stopping_patience"], ctx["deadline"], inner_state, delta)
    duration = inner_log["best_epoch"]
    model, outer_log = train_weighted(weighting, settings, pre, transform, part["transfer_train"], seed, duration, budget,
                                      weights, family, deadline=ctx["deadline"], initial_player_state=outer_state,
                                      delta=delta)
    heldout = part["heldout"]
    rates, games = predict_rates(model, pre, transform, heldout)
    path = ctx["checkpoints"] / f"{variant}_{weighting}_c{index}_{year}_s{seed}.pt"
    torch.save({"state_dict": model.state_dict(), "settings": settings, "family": family, "kind": kind,
                "history": history, "context": context, "duration": duration, "weighting": weighting,
                "preprocessing": pre.metadata(), "targets": transform.metadata()}, path)
    save_predictions(ctx["stream"], key(variant, weighting), index, seed, year, heldout, rates, games)
    log = {"variant": variant, "weighting": weighting, "kind": kind, "family": family, "history": history,
           "context": context, "configuration_index": index, "settings": settings, "year": year, "seed": seed,
           "duration": duration, "inner_training": inner_log, "outer_training": outer_log,
           "metrics": score(heldout, rates, games, fold["scales"]), "checkpoint": str(path),
           "checkpoint_sha256": digest(path)}
    if sources:
        log.update(inner_pretraining_checkpoint_sha256=sources["inner"][1]["checkpoint_sha256"],
                   pretraining_checkpoint_sha256=sources["outer"][1]["checkpoint_sha256"])
    return log


def key(variant, weighting):
    return f"{variant}@{weighting}"


# ---------- inputs and plan ----------

def parse_variant(variant):
    """(kind, family, history, context) for an R3 rate-output variant name; fails on anything else."""
    stem, _, ending = variant.rpartition("_")
    prefix, _, history = stem.rpartition("_h")
    for family, kind in (("ridge", "ridge"), ("boosted_tree", "boosted_tree"), ("mlp", "rates_scratch"),
                         ("gru", "rates_scratch"), ("mlp_pretrained", "rates_pretrained"),
                         ("gru_pretrained", "rates_pretrained")):
        if prefix == family:
            base = family.split("_pretrained")[0]
            parsed = (kind, base, int(history), ending == "destination")
            suffix = KIND_SUFFIX.get(kind, "")
            if ending not in ("player", "destination") or variant_name(base + suffix, parsed[2], parsed[3]) != variant:
                break
            return parsed
    raise ValueError(f"Not a GP-weighting suite variant: {variant}")


def load_inputs(config_path):
    config = json.loads(config_path.read_text())
    if config["status"] != "frozen":
        raise ValueError("Freeze the GP-weighting contract before running")
    dev = json.loads(Path(config["development_config"]).read_text())
    budget = json.loads(Path(config["compute"]["budget_contract"]).read_text())["compute_budget"]
    manifest, rows = load_dataset(dev["dataset_dir"], dev["dataset_version"])
    r3_path = Path(config["development_run"])
    r3 = json.loads(r3_path.read_text())
    verification = json.loads(Path(config["development_verification"]).read_text())
    current = {str(p): digest(p) for p in SCRIPTS if p.name in R3_SCRIPTS}
    pins = ((r3_path, config["development_run_sha256"]),
            (r3_path.parent / "predictions.jsonl", config["development_predictions_sha256"]),
            (Path(config["r4_report"]), config["r4_report_sha256"]), (Path(config["prior_run"]), config["prior_run_sha256"]))
    if any(digest(path) != pinned for path, pinned in pins):
        raise ValueError("A pinned R3, R4 or prior-run file changed")
    if (r3["status"] != "complete" or verification["run_sha256"] != digest(r3_path)
            or not verification["predictions_masks_scores_reproduced"] or r3["scripts"] != current
            or r3["flat_sha256"] != manifest["outputs"]["flat.jsonl"]["sha256"] or r3["config"] != dev
            or r3["test_2025_evaluated"] or digest(config["development_pilot"]) != r3["pilot_sha256"]):
        raise ValueError("Requires the verified, complete R3 run with unchanged code, config and data")
    prior = json.loads(Path(config["prior_run"]).read_text())
    if prior["status"] != "complete" or prior.get("test_2025_evaluated"):
        raise ValueError("Prior run must be complete and must not have evaluated 2025")
    if config["development_years"] != dev["development_years"] or config["suite"]["seeds"] != dev["seeds"]:
        raise ValueError("Years and seeds must match R3")
    return config, dev, budget, manifest, rows, r3, prior


def suite(config, r3):
    variants = [v for v in r3["selected"] if v != "persistence" and "_totals_" not in v]
    if not set(config["suite"]["decision_variants"]) <= set(variants):
        raise ValueError("Decision variants must be in the suite")
    return {v: (*parse_variant(v), r3["selected"][v]["configuration_index"]) for v in variants}


def estimate_hours(variants, dev, budget, folds, pilot):
    """2x (neural step ceilings x pilot seconds per step + tabular fits x pilot seconds per fit), all weightings."""
    timed = {(m["kind"], m["family"], m["context"]): m["seconds_per_step"] for m in pilot["measurements"]}
    batch, seeds, years = budget["batch_size"], len(dev["seeds"]), dev["development_years"]
    tabular = pilot["tabular_seconds_per_fit"]
    seconds, encoders = 0.0, set()
    for kind, family, history, context, index in variants.values():
        for year in years:
            part = folds[year]["part"]
            if kind == "ridge":
                seconds += tabular["ridge"]
            elif kind == "boosted_tree":
                seconds += 2 * seeds * tabular["boosted_tree"]
            else:
                steps = sum(math.ceil(len(supervised(part[n])) / batch) for n in ("internal_transfer_train", "transfer_train"))
                seconds += seeds * steps * budget["max_transfer_epochs"] * timed[("rates_scratch", family, context)]
                if kind == "rates_pretrained" and (family, index, year) not in encoders:
                    encoders.add((family, index, year))
                    steps = sum(math.ceil(len(supervised(part[p + n])) / batch) for p in ("", "internal_")
                                for n in ("pretraining_duration_train", "pretraining"))
                    seconds += seeds * steps * budget["max_pretraining_epochs"] * timed[("pretraining", family, False)]
    return 2 * len(WEIGHTINGS) * seconds / 3600


def fits_for_weighting(ctx, dev, variants, weighting, log, account):
    """Every suite fit for one weighting, in R3 order; pretrained encoders are shared by player/destination."""
    encoders = {}
    for name, (kind, family, history, context, index) in variants.items():
        settings = dev["tabular" if kind in ("ridge", "boosted_tree") else "neural"][family][index]
        if settings != ctx["selected_settings"][name]:
            raise ValueError(f"{name}: settings differ from the R3 selection")
        for year in dev["development_years"]:
            for seed in ([0] if kind == "ridge" else dev["seeds"]):
                if kind in ("ridge", "boosted_tree"):
                    log(tabular_fit(ctx, weighting, name, family, history, context, index, settings, year, seed))
                    continue
                sources = None
                if kind == "rates_pretrained":
                    cache = (family, index, year, seed)
                    if cache not in encoders:
                        encoders[cache] = {}
                        for stage in ("inner", "outer"):
                            state, report = pretrain(ctx, weighting, family, index, settings, year, stage == "inner", seed)
                            ctx["pretraining_reports"].append(report)
                            encoders[cache][stage] = (state, report)
                    sources = encoders[cache]
                log(neural_fit(ctx, weighting, name, kind, family, history, context, index, settings, year, seed, sources))
        account("running")


# ---------- report ----------

def report(config, dev, folds, r3, variants, groups, r3_groups, fits):
    years, bootstrap = dev["development_years"], {"repetitions": 1000, "groupings": ["athlete", "destination"]}
    cohorts = {y: [r for r in folds[y]["part"]["heldout"] if rate_pair(r)] for y in years}
    scales = {y: folds[y]["scales"]["all_accepted"]["outer"] for y in years}
    slices = {"gp_ge_4": lambda r: r["targets"][2] >= 4, "gp_ge_7": lambda r: r["targets"][2] >= 7}
    errors, scores, reproduction = {}, {}, {}
    for v, (kind, family, history, context, index) in variants.items():
        errors[v], scores[v] = {}, {}
        for w in WEIGHTINGS:
            preds = {y: seed_arrays(groups, key(v, w), index, y, cohorts[y]) for y in years}
            errors[v][w] = {y: normalized(cohorts[y], preds[y], scales[y]) for y in years}
            chosen = {y: [f for f in fits if f["variant"] == v and f["weighting"] == w and f["year"] == y] for y in years}
            by_year = {str(y): slice_score(cohorts[y], errors[v][w][y]) for y in years}
            for y in years:
                fit_mean = float(np.mean([f["metrics"]["primary_rate_score"] for f in chosen[y]]))
                if not math.isclose(fit_mean, by_year[str(y)], rel_tol=1e-12):
                    raise ValueError(f"{v} {w} {y}: row errors do not reproduce fit scores")
            entry = {"by_year": by_year, "selection_score": float(np.mean(list(by_year.values()))),
                     "seed_score_std_ddof0": {str(y): float(np.std([f["metrics"]["primary_rate_score"] for f in chosen[y]]))
                                              for y in years},
                     "sensitivity_excluding_numerator_disagreement": float(np.mean([np.mean(
                         [f["metrics"]["sensitivity"][VARIANTS[1]]["primary_rate_score"] for f in chosen[y]]) for y in years])),
                     "durations": {str(y): [f["duration"] for f in chosen[y]] for y in years},
                     "raw_by_position": {str(y): mean_by_position(chosen[y]) for y in years},
                     "slices": {}}
            for label, keep in slices.items():
                per_year = {}
                for y in years:
                    mask = np.array([keep(r) for r in cohorts[y]])
                    per_year[str(y)] = slice_score([r for r, k in zip(cohorts[y], mask) if k], errors[v][w][y][mask])
                defined = None not in per_year.values()
                entry["slices"][label] = {"by_year": per_year, "mean": float(np.mean(list(per_year.values()))) if defined else None,
                                          "rows": {str(y): int(sum(keep(r) for r in cohorts[y])) for y in years}}
            scores[v][w] = entry
        r3_preds = {y: seed_arrays(r3_groups, v, index, y, folds[y]["part"]["heldout"]) for y in years}
        uniform = {y: seed_arrays(groups, key(v, "uniform"), index, y, folds[y]["part"]["heldout"]) for y in years}
        reproduction[v] = {"family": family, "kind": kind,
                           "exact": all(np.array_equal(np.array(uniform[y]), np.array(r3_preds[y])) for y in years),
                           "max_abs_rate_difference": float(max(np.abs(np.array(uniform[y]) - np.array(r3_preds[y])).max()
                                                                for y in years)),
                           "r3_selection_score": r3["selected"][v]["selection_score"],
                           "uniform_refit_selection_score": scores[v]["uniform"]["selection_score"]}
    full = {y: {"rows": cohorts[y]} for y in years}
    comparisons = {}
    for v in variants:
        for w in WEIGHTINGS[1:]:
            rowwise = {s: {y: errors[v][s][y].mean(axis=1) for y in years} for s in ("uniform", w)}
            comparisons[f"{v}:{w}_minus_uniform"] = {
                "variant": v, "weighting": w,
                "difference": scores[v][w]["selection_score"] - scores[v]["uniform"]["selection_score"],
                "by_year": {str(y): scores[v][w]["by_year"][str(y)] - scores[v]["uniform"]["by_year"][str(y)] for y in years},
                "intervals": intervals(full, rowwise["uniform"], rowwise[w], bootstrap),
                "sensitivity_excluding_numerator_disagreement_difference":
                    scores[v][w]["sensitivity_excluding_numerator_disagreement"]
                    - scores[v]["uniform"]["sensitivity_excluding_numerator_disagreement"],
                "slice_differences": {label: (scores[v][w]["slices"][label]["mean"] - scores[v]["uniform"]["slices"][label]["mean"])
                                      if scores[v][w]["slices"][label]["mean"] is not None else None for label in slices}}
    decisions = {}
    for v in config["suite"]["decision_variants"]:
        qualifying = []
        for w in WEIGHTINGS[1:]:
            item = comparisons[f"{v}:{w}_minus_uniform"]
            if (item["difference"] < 0 and all(item["intervals"][g]["interval_95_percentile"][1] < 0 for g in bootstrap["groupings"])
                    and all(d < 0 for d in item["by_year"].values())):
                qualifying.append(w)
        adopted = min(qualifying, key=lambda w: scores[v][w]["selection_score"]) if qualifying else "uniform"
        decisions[v] = {"qualifying": qualifying, "adopted": adopted}
    r4 = json.loads(Path(config["r4_report"]).read_text())["selection_record"]
    suite_scores = {v: s["selection_score"] for v, s in r4["variants"].items() if "_totals_" not in v}
    for v, d in decisions.items():
        if d["adopted"] != "uniform":
            suite_scores[v] = scores[v][d["adopted"]]["selection_score"]
    adopted = [v for v, d in decisions.items() if d["adopted"] != "uniform"]
    others = min(s for v, s in suite_scores.items() if v not in adopted)
    winners = [v for v in adopted if suite_scores[v] < others]  # exact ties keep the R4 champion
    champion = min(winners, key=suite_scores.get) if winners else r4["champion"]
    return {"contract_version": config["contract_version"], "test_2025_evaluated": False, "scores": scores,
            "comparisons": comparisons, "uniform_reproduction": reproduction, "decisions": decisions,
            "champion": {"r4": r4["champion"], "after_decision": champion,
                         "adopted_weighting": decisions[champion]["adopted"] if champion in decisions else "uniform"}}


# ---------- modes ----------

def provenance(config_path, config):
    return {"config_sha256": digest(config_path), "development_run_sha256": digest(config["development_run"]),
            "prior_run_sha256": digest(config["prior_run"]), "scripts": {str(p): digest(p) for p in SCRIPTS}}


def run(args):
    config, dev, budget, manifest, rows, r3, prior = load_inputs(args.config)
    consumed = prior["cumulative_development_hours"]
    if args.prior_failed_run is not None:
        failed = json.loads(args.prior_failed_run.read_text())
        if (failed["status"] != "failed" or failed["config_sha256"] != digest(args.config)
                or failed["cumulative_development_hours"] < consumed):
            raise ValueError("Prior failed run must use this contract and account for the prior run")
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
           "folds": {y: fold_data(manifest, rows, y, minimum) for y in years},
           "checkpoints": args.output_dir / "checkpoints", "pretraining_dir": args.output_dir / "pretraining",
           "pretraining_reports": [], "selected_settings": {v: s["settings"] for v, s in r3["selected"].items()}}
    variants = suite(config, r3)
    estimate = estimate_hours(variants, dev, budget, ctx["folds"], json.loads(Path(config["development_pilot"]).read_text()))
    if estimate > remaining:
        raise RuntimeError(f"Estimate {estimate:.3f} h exceeds the remaining {remaining:.3f} h")
    ctx["checkpoints"].mkdir(parents=True)
    ctx["pretraining_dir"].mkdir()
    result = {"created_at": datetime.now(timezone.utc).isoformat(), **provenance(args.config, config), "config": config,
              "status": "running", "prior_development_hours": consumed,
              "prior_failed_run_sha256": digest(args.prior_failed_run) if args.prior_failed_run else None,
              "estimated_hours_with_2x_margin": estimate, "suite": {v: list(s) for v, s in variants.items()},
              "fits": [], "pretraining": ctx["pretraining_reports"], "test_2025_evaluated": False}

    def account(status):
        result["status"] = status
        result["elapsed_seconds"] = time.perf_counter() - started
        result["development_device_hours"] = result["elapsed_seconds"] / 3600
        result["cumulative_development_hours"] = consumed + result["development_device_hours"]
        write_json(args.output_dir / "run.json", result)
        if result["cumulative_development_hours"] > budget["development_device_hours"]:
            raise RuntimeError("Development compute budget exhausted")

    def log(fit):
        result["fits"].append(fit)
        print(f"{fit['variant']} {fit['weighting']} {fit['year']} s{fit['seed']}: "
              f"S={fit['metrics']['primary_rate_score']:.4f} duration={fit['duration']}", flush=True)

    try:
        account("running")
        with (args.output_dir / "predictions.jsonl").open("w") as ctx["stream"]:
            for weighting in WEIGHTINGS:
                fits_for_weighting(ctx, dev, variants, weighting, log, account)
        result["predictions_sha256"] = digest(args.output_dir / "predictions.jsonl")
        account("analyzing")
        analysis = report(config, dev, ctx["folds"], r3, variants, r3_predictions(args.output_dir),
                          r3_predictions(Path(config["development_run"]).parent), result["fits"])
        write_json(args.output_dir / "report.json", analysis)
        result["report_sha256"] = digest(args.output_dir / "report.json")
        write_summary(args.output_dir / "summary.md", analysis)
        account("analyzing")
    except BaseException:
        result["status"] = "failed"
        result["elapsed_seconds"] = time.perf_counter() - started
        result["development_device_hours"] = result["elapsed_seconds"] / 3600
        result["cumulative_development_hours"] = consumed + result["development_device_hours"]
        write_json(args.output_dir / "run.json", result)
        raise
    account("complete")  # the budget was checked by the last account("analyzing")
    print(f"GP weighting complete: {result['development_device_hours']:.3f} CPU hours; cumulative "
          f"{result['cumulative_development_hours']:.3f}", flush=True)


def run_verify(args):
    config, dev, budget, manifest, rows, r3, prior = load_inputs(args.config)
    run_path = args.output_dir / "run.json"
    result = json.loads(run_path.read_text())
    current = provenance(args.config, config)
    if result["status"] != "complete" or any(result[k] != v for k, v in current.items()) or result["config"] != config:
        raise ValueError("Run is incomplete or its contract, inputs or code changed")
    if digest(args.output_dir / "predictions.jsonl") != result["predictions_sha256"]:
        raise ValueError("Predictions changed")
    torch.set_num_threads(dev["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    minimum = manifest["config"]["scale_min_training_rate_pairs"]
    ctx = {"config": dev, "transforms": {},
           "folds": {y: fold_data(manifest, rows, y, minimum) for y in dev["development_years"]}}
    groups = r3_predictions(args.output_dir)
    variants = suite(config, r3)
    if {v: list(s) for v, s in variants.items()} != result["suite"]:
        raise ValueError("Suite differs from the recorded run")
    expected = sum(len(dev["development_years"]) * (1 if s[0] == "ridge" else len(dev["seeds"])) for s in variants.values())
    if len(result["fits"]) != expected * len(WEIGHTINGS) or len(groups) != len(variants) * len(WEIGHTINGS) * len(dev["development_years"]):
        raise ValueError("Fit or prediction counts differ from the suite")
    for fit in result["fits"]:
        year, fold = fit["year"], ctx["folds"][fit["year"]]
        heldout = fold["part"]["heldout"]
        records = groups[(key(fit["variant"], fit["weighting"]), fit["configuration_index"], year)][fit["seed"]]
        if digest(fit["checkpoint"]) != fit["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint changed: {fit['checkpoint']}")
        if fit["kind"] in ("ridge", "boosted_tree"):
            with open(fit["checkpoint"], "rb") as stream:
                saved = pickle.load(stream)
            pre, transform = tabular_transforms(ctx, year, False, fit["history"], fit["context"])
            rates, games = predict_tabular(saved["models"], pre, transform, heldout)
        else:
            saved = torch.load(fit["checkpoint"], weights_only=True)
            pre, transform = neural_transforms(ctx, year, False, fit["history"], fit["context"], "rates")
            if saved["preprocessing"] != pre.metadata() or saved["targets"] != transform.metadata():
                raise ValueError(f"{fit['checkpoint']}: transforms differ from a deterministic refit")
            model = build_network(saved["settings"], pre.features(heldout[:1]), saved["family"])
            model.load_state_dict(saved["state_dict"])
            rates, games = predict_rates(model, pre, transform, heldout)
        if saved["weighting"] != fit["weighting"] or saved["duration"] != fit["duration"]:
            raise ValueError(f"{fit['checkpoint']}: weighting or duration differs")
        if ([r["example_id"] for r in records] != [r["example_id"] for r in heldout]
                or not np.array_equal(rates, [r["rates"] for r in records])
                or not np.array_equal(games, [r["games"] for r in records])
                or score(heldout, rates, games, fold["scales"]) != fit["metrics"]):
            raise ValueError(f"{fit['variant']} {fit['weighting']} {year} s{fit['seed']}: predictions or scores differ")
    encoders = {item["checkpoint_sha256"] for item in result["pretraining"]}
    for item in result["pretraining"]:
        if digest(item["checkpoint"]) != item["checkpoint_sha256"]:
            raise ValueError(f"Pretraining checkpoint changed: {item['checkpoint']}")
    if any(f["kind"] == "rates_pretrained" and not {f["pretraining_checkpoint_sha256"], f["inner_pretraining_checkpoint_sha256"]} <= encoders
           for f in result["fits"]):
        raise ValueError("A pretrained fine-tune does not link to a recorded pretraining checkpoint")
    analysis = report(config, dev, ctx["folds"], r3, variants, groups,
                      r3_predictions(Path(config["development_run"]).parent), result["fits"])
    if (json.loads(json.dumps(analysis)) != json.loads((args.output_dir / "report.json").read_text())
            or digest(args.output_dir / "report.json") != result["report_sha256"]):
        raise ValueError("Recomputed report differs")
    write_json(args.output_dir / "verification.json", {
        "created_at": datetime.now(timezone.utc).isoformat(), "run_sha256": digest(run_path),
        "report_sha256": result["report_sha256"], "fits_verified": len(result["fits"]),
        "pretraining_checkpoints_verified": len(result["pretraining"]), "report_reproduced": True,
        "elapsed_seconds": time.perf_counter() - started, "test_2025_evaluated": False})
    print(f"Verified {len(result['fits'])} fits, {len(result['pretraining'])} pretraining checkpoints and the report",
          flush=True)


def write_summary(path, analysis):
    lines = ["# GP-weighted rate training", "", "S on the frozen R3 held-out cohort (lower is better). 2025 was not evaluated.", "",
             "| Variant | uniform | sqrt_gp | gp |", "| --- | ---: | ---: | ---: |"]
    for v, item in sorted(analysis["scores"].items(), key=lambda kv: kv[1]["uniform"]["selection_score"]):
        lines.append(f"| {v} | " + " | ".join(f"{item[w]['selection_score']:.4f}" for w in WEIGHTINGS) + " |")
    lines += ["", "| Comparison | Difference | Athlete 95% | Destination 95% |", "| --- | ---: | --- | --- |"]
    for name, item in analysis["comparisons"].items():
        a, d = (item["intervals"][g]["interval_95_percentile"] for g in ("athlete", "destination"))
        lines.append(f"| {name} | {item['difference']:+.4f} | [{a[0]:+.4f}, {a[1]:+.4f}] | [{d[0]:+.4f}, {d[1]:+.4f}] |")
    lines += ["", f"Decisions: {json.dumps(analysis['decisions'])}", f"Champion: {json.dumps(analysis['champion'])}"]
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "verify"))
    parser.add_argument("--config", type=Path, default=Path("config/regular_season_rates_gp_weighting.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/regular_season_rates/gp_weighting"))
    parser.add_argument("--prior-failed-run", type=Path, help="Failed run whose compute carries forward")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        (run if args.mode == "run" else run_verify)(args)


if __name__ == "__main__":
    main()
