"""Destination portal-movement ablation (pre-R5) under config/regular_season_rates_portal.json.

`run` refits every R3-selected destination-aware rate-output variant at its R3 configuration in four arms.
Each arm's rows are rates-v1 with explicitly selected portal-movement-v2 columns appended to the destination
vector (transfer rows only; same-school rows get null, masked values):
  baseline          no new columns (R3 inputs; must reproduce R3 exactly)
  departures_only   year-relative departures                       (decision arm)
  portal            year-relative arrivals, departures, unknown    (descriptive)
  portal_raw        raw arrivals, departures, unknown              (descriptive)
The unchanged R3 fit functions and RatePreprocessor read the whole destination vector, so arms differ only in
their rows. Player-only variants never read it and are not refit. `verify` reloads every checkpoint and
recomputes the report. 2025 is never touched.
"""

import argparse
import json
import math
import pickle
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import run_rates
from phase2_models import POSITIONS, digest
from rate_models import RatePreprocessor, build_network, predict_rates, predict_tabular, rate_pair
from run_rates import VARIANTS, fold_data, mean_by_position, neural_transforms, score, tabular_transforms, write_json
from run_rates_gp_weighting import WEIGHTINGS, estimate_hours, load_inputs, suite
from run_rates_r4 import intervals, normalized, r3_predictions, seed_arrays, slice_score

HERE = Path(__file__)
SCRIPTS = [HERE] + [HERE.with_name(n) for n in ("run_rates.py", "rate_models.py", "phase2_models.py",
                                                 "run_rates_r4.py", "run_rates_gp_weighting.py", "run_phase5.py")]
ARMS = ("baseline", "departures_only", "portal", "portal_raw")
DECISION_ARM = "departures_only"
BASE_WIDTH = 6
PORTAL_FIELDS = ["arrivals", "departures", "departures_destination_unknown"]
ARM_COLUMNS = {"baseline": ("relative_values", []), "departures_only": ("relative_values", [1]),
               "portal": ("relative_values", [0, 1, 2]), "portal_raw": ("values", [0, 1, 2])}


# ---------- portal inputs ----------

def load_portal(config, manifest):
    """Hash-verified portal-movement example features, built from the same base source table as rates-v1."""
    directory = Path(config["portal_dir"])
    portal = json.loads((directory / "manifest.json").read_text())
    if portal["version"] != config["portal_version"] or portal["schema"]["example_fields"] != PORTAL_FIELDS:
        raise ValueError(f"Expected {config['portal_version']} with fields {PORTAL_FIELDS}")
    path = directory / "example_features.jsonl"
    if digest(path) != portal["outputs"]["example_features.jsonl"]["sha256"]:
        raise ValueError("Portal features do not match their manifest")
    builder = HERE.with_name("portal_movement.py")
    if digest(builder) not in portal["script_hashes"].values():
        raise ValueError("Portal features were built by a different portal_movement.py")
    source = f"{manifest['config']['base_dataset_dir']}/source.jsonl"
    if portal["inputs"].get(source) is None or portal["inputs"][source] != manifest["inputs"].get(source):
        raise ValueError("Portal features and rates-v1 come from different base source tables")
    features = {}
    for line in path.open():
        row = json.loads(line)
        if row["example_id"] in features:
            raise ValueError(f"Duplicate portal feature row: {row['example_id']}")
        for field in ("values", "relative_values"):
            if len(row[field]) != len(PORTAL_FIELDS) or not all(math.isfinite(v) for v in row[field]):
                raise ValueError(f"{row['example_id']}: invalid {field}")
        if row["mask"] != [True] * len(PORTAL_FIELDS):
            raise ValueError(f"{row['example_id']}: portal features must be fully observed")
        features[row["example_id"]] = row
    return portal, features


def arm_rows(rows, features, arm):
    """rates-v1 rows with the arm's portal columns appended to the destination vector."""
    field, columns = ARM_COLUMNS[arm]
    transfers = {k for k, r in rows.items() if r["cohort"] == "transfer"}
    if not transfers <= features.keys():
        raise ValueError("A transfer row has no portal features")
    if any(f["outcome_year"] != 2025 for k, f in features.items() if k not in transfers):
        raise ValueError("Portal features cover a non-reserved example absent from rates-v1")
    out = {}
    for key, row in rows.items():
        if len(row["destination"]) != BASE_WIDTH:
            raise ValueError(f"{key}: rates-v1 destination width is not {BASE_WIDTH}")
        if row["cohort"] == "transfer":
            if (features[key]["position_group"], features[key]["outcome_year"]) != (row["position"], row["outcome_year"]):
                raise ValueError(f"{key}: portal features disagree on position or outcome year")
            added, mask = [features[key][field][i] for i in columns], [True] * len(columns)
        else:
            added, mask = [None] * len(columns), [False] * len(columns)
        out[key] = {**row, "destination": row["destination"] + added, "destination_mask": row["destination_mask"] + mask}
    return out


def feature_distribution(features, rows):
    """Per outcome year and portal column: mean, min, max over non-reserved transfer rows."""
    by_year = defaultdict(list)
    for key, row in rows.items():
        if row["cohort"] == "transfer":
            by_year[row["outcome_year"]].append(features[key])
    return {str(y): {f"{field}:{name}": {"mean": float(np.mean([r[field][i] for r in items])),
                                         "min": float(min(r[field][i] for r in items)),
                                         "max": float(max(r[field][i] for r in items))}
                     for field in ("values", "relative_values") for i, name in enumerate(PORTAL_FIELDS)}
            for y, items in sorted(by_year.items())}


def destination_suite(config, r3):
    variants = {v: s for v, s in suite(config, r3).items() if s[3]}
    if any(not v.endswith("_destination") for v in variants) or not variants:
        raise ValueError("Suite must be the destination-aware variants")
    return variants


# ---------- fits ----------

def arm_fits(ctx, dev, variants, arm, log, account):
    """Every suite fit for one arm through the R3 fit functions; pretrained encoders shared across variants."""
    encoders = {}
    with (ctx["output"] / "predictions.jsonl").open("w") as ctx["stream"]:
        for name, (kind, family, history, context, index) in variants.items():
            settings = dev["tabular" if kind in ("ridge", "boosted_tree") else "neural"][family][index]
            if settings != ctx["selected_settings"][name]:
                raise ValueError(f"{name}: settings differ from the R3 selection")
            for year in dev["development_years"]:
                for seed in ([0] if kind == "ridge" else dev["seeds"]):
                    if kind in ("ridge", "boosted_tree"):
                        fit = run_rates.tabular_fit(ctx, family, history, context, index, settings, year, seed)
                    else:
                        sources = None
                        if kind == "rates_pretrained":
                            cache = (family, index, year, seed)
                            if cache not in encoders:
                                encoders[cache] = {}
                                for stage in ("inner", "outer"):
                                    state, report_ = run_rates.pretrain(ctx, family, index, settings, year,
                                                                        stage == "inner", seed)
                                    ctx["pretraining_reports"].append({**report_, "arm": arm})
                                    encoders[cache][stage] = (state, report_)
                            sources = encoders[cache]
                        fit = run_rates.neural_fit(ctx, kind, family, history, context, index, settings, year, seed, sources)
                    if fit["variant"] != name:
                        raise ValueError(f"Fit named {fit['variant']}, expected {name}")
                    log({**fit, "arm": arm})
            account("running")


def check_pretraining(reports, arms=ARMS):
    """Pretraining is player-only, so every arm's encoder checkpoints must equal the baseline's byte for byte."""
    by_key = defaultdict(dict)
    for item in reports:
        key = (item["family"], item["configuration_index"], item["year"], item["internal"], item["seed"])
        if item["arm"] in by_key[key]:
            raise ValueError(f"Duplicate pretraining checkpoint: {key} {item['arm']}")
        by_key[key][item["arm"]] = item["checkpoint_sha256"]
    for key, by_arm in by_key.items():
        if set(by_arm) != set(arms) or len(set(by_arm.values())) != 1:
            raise ValueError(f"Pretraining checkpoints differ across arms: {key} {by_arm}")
    return len(by_key)


# ---------- report ----------

def report(config, dev, folds, r3, variants, groups, r3_groups, fits, features, rows):
    """Per-arm scores, arm - baseline comparisons, baseline reproduction of R3, decisions and champion."""
    years, bootstrap = dev["development_years"], {"repetitions": 1000, "groupings": ["athlete", "destination"]}
    cohorts = {y: [r for r in folds[y]["part"]["heldout"] if rate_pair(r)] for y in years}
    scales = {y: folds[y]["scales"]["all_accepted"]["outer"] for y in years}
    reentry = {k for k, f in features.items() if f["own_entry_reentry"]}
    arrivals = {k: f["values"][0] > 0 for k, f in features.items()}
    subsets = {"excluding_reentry": lambda r: r["example_id"] not in reentry,
               "arrivals_positive": lambda r: arrivals[r["example_id"]],
               "arrivals_zero": lambda r: not arrivals[r["example_id"]]}
    errors, scores, reproduction = {}, {}, {}
    for v, (kind, family, history, context, index) in variants.items():
        errors[v], scores[v] = {}, {}
        for arm in ARMS:
            preds = {y: seed_arrays(groups[arm], v, index, y, cohorts[y]) for y in years}
            errors[v][arm] = {y: normalized(cohorts[y], preds[y], scales[y]) for y in years}
            chosen = {y: [f for f in fits if f["variant"] == v and f["arm"] == arm and f["year"] == y] for y in years}
            by_year = {str(y): slice_score(cohorts[y], errors[v][arm][y]) for y in years}
            for y in years:
                fit_mean = float(np.mean([f["metrics"]["primary_rate_score"] for f in chosen[y]]))
                if not math.isclose(fit_mean, by_year[str(y)], rel_tol=1e-12):
                    raise ValueError(f"{v} {arm} {y}: row errors do not reproduce fit scores")
            subset_scores = {}
            for name, keep in subsets.items():
                subset_scores[name] = {}
                for y in years:
                    selected = np.array([keep(r) for r in cohorts[y]], dtype=bool)
                    subset_scores[name][str(y)] = slice_score([r for r, k in zip(cohorts[y], selected) if k],
                                                              errors[v][arm][y][selected])
            scores[v][arm] = {
                "by_year": by_year, "selection_score": float(np.mean(list(by_year.values()))),
                "seed_score_std_ddof0": {str(y): float(np.std([f["metrics"]["primary_rate_score"] for f in chosen[y]]))
                                         for y in years},
                "sensitivity_excluding_numerator_disagreement": float(np.mean([np.mean(
                    [f["metrics"]["sensitivity"][VARIANTS[1]]["primary_rate_score"] for f in chosen[y]]) for y in years])),
                "subsets_by_year": subset_scores,
                "durations": {str(y): [f["duration"] for f in chosen[y]] for y in years},
                "raw_by_position": {str(y): mean_by_position(chosen[y]) for y in years}}
        r3_preds = {y: seed_arrays(r3_groups, v, index, y, folds[y]["part"]["heldout"]) for y in years}
        refit = {y: seed_arrays(groups["baseline"], v, index, y, folds[y]["part"]["heldout"]) for y in years}
        reproduction[v] = {"family": family, "kind": kind,
                           "exact": all(np.array_equal(np.array(refit[y]), np.array(r3_preds[y])) for y in years),
                           "max_abs_rate_difference": float(max(np.abs(np.array(refit[y]) - np.array(r3_preds[y])).max()
                                                                for y in years)),
                           "r3_selection_score": r3["selected"][v]["selection_score"],
                           "baseline_refit_selection_score": scores[v]["baseline"]["selection_score"]}
    full = {y: {"rows": cohorts[y]} for y in years}
    comparisons = {}
    for v in variants:
        for arm in ARMS[1:]:
            rowwise = {a: {y: errors[v][a][y].mean(axis=1) for y in years} for a in ("baseline", arm)}
            base, new = scores[v]["baseline"], scores[v][arm]
            comparisons[f"{v}:{arm}_minus_baseline"] = {
                "variant": v, "arm": arm, "difference": new["selection_score"] - base["selection_score"],
                "by_year": {str(y): new["by_year"][str(y)] - base["by_year"][str(y)] for y in years},
                "intervals": intervals(full, rowwise["baseline"], rowwise[arm], bootstrap),
                "sensitivity_excluding_numerator_disagreement_difference":
                    new["sensitivity_excluding_numerator_disagreement"] - base["sensitivity_excluding_numerator_disagreement"],
                "subset_differences_by_year": {
                    name: {str(y): (None if new["subsets_by_year"][name][str(y)] is None
                                    or base["subsets_by_year"][name][str(y)] is None
                                    else new["subsets_by_year"][name][str(y)] - base["subsets_by_year"][name][str(y)])
                           for y in years} for name in subsets}}
    decisions = {}
    for v in config["suite"]["decision_variants"]:
        item = comparisons[f"{v}:{DECISION_ARM}_minus_baseline"]
        adopt = (item["difference"] < 0
                 and all(item["intervals"][g]["interval_95_percentile"][1] < 0 for g in bootstrap["groupings"])
                 and all(d < 0 for d in item["by_year"].values()))
        decisions[v] = {"adopted": DECISION_ARM if adopt else "baseline"}
    r4 = json.loads(Path(config["r4_report"]).read_text())["selection_record"]
    suite_scores = {v: s["selection_score"] for v, s in r4["variants"].items() if "_totals_" not in v}
    adopted = [v for v, d in decisions.items() if d["adopted"] != "baseline"]
    for v in adopted:
        suite_scores[v] = scores[v][DECISION_ARM]["selection_score"]
    others = min(s for v, s in suite_scores.items() if v not in adopted)
    winners = [v for v in adopted if suite_scores[v] < others]  # exact ties keep the R4 champion
    champion = min(winners, key=suite_scores.get) if winners else r4["champion"]
    return {"contract_version": config["contract_version"], "test_2025_evaluated": False,
            "feature_distribution_by_year": feature_distribution(features, rows),
            "reentry_heldout_rate_pairs": {str(y): sum(r["example_id"] in reentry for r in cohorts[y]) for y in years},
            "scores": scores, "comparisons": comparisons, "baseline_reproduction": reproduction, "decisions": decisions,
            "champion": {"r4": r4["champion"], "after_decision": champion,
                         "adopted_arm": decisions[champion]["adopted"] if champion in decisions else "baseline"}}


# ---------- modes ----------

def same_values(a, b):
    """Nested dicts of arrays/scalars compared element-wise."""
    if isinstance(a, dict) or isinstance(b, dict):
        return isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys() and all(same_values(a[k], b[k]) for k in a)
    return np.array_equal(np.asarray(a), np.asarray(b))


def provenance(config_path, config):
    return {"config_sha256": digest(config_path), "development_run_sha256": digest(config["development_run"]),
            "prior_run_sha256": digest(config["prior_run"]), "scripts": {str(p): digest(p) for p in SCRIPTS}}


def contexts(config, dev, budget, manifest, rows, r3, output_dir, deadline):
    """One R3-style context per arm; arms share partitions, cohorts and scales."""
    portal, features = load_portal(config, manifest)
    minimum = manifest["config"]["scale_min_training_rate_pairs"]
    out = {}
    for arm in ARMS:
        current = arm_rows(rows, features, arm)
        out[arm] = {"config": dev, "budget": budget, "minimum": minimum, "transforms": {}, "deadline": deadline,
                    "folds": {y: fold_data(manifest, current, y, minimum) for y in dev["development_years"]},
                    "output": output_dir / arm, "checkpoints": output_dir / arm / "checkpoints",
                    "pretraining_dir": output_dir / arm / "pretraining", "pretraining_reports": [],
                    "selected_settings": {v: s["settings"] for v, s in r3["selected"].items()}}
    for y in dev["development_years"]:
        a = out["baseline"]["folds"][y]
        for arm in ARMS[1:]:
            b = out[arm]["folds"][y]
            if ({k: [r["example_id"] for r in v] for k, v in a["part"].items()}
                    != {k: [r["example_id"] for r in v] for k, v in b["part"].items()}
                    or not same_values(a["scales"], b["scales"])):
                raise ValueError(f"{y}: {arm} differs from baseline in partitions or scales")
    return out, portal, features


def run(args):
    config, dev, budget, manifest, rows, r3, prior = load_inputs(args.config)
    consumed = prior["cumulative_development_hours"]
    remaining = budget["development_device_hours"] - consumed
    if args.output_dir.exists():
        raise FileExistsError(f"Use a new output directory to preserve previous runs: {args.output_dir}")
    torch.set_num_threads(dev["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    ctxs, portal, features = contexts(config, dev, budget, manifest, rows, r3, args.output_dir, started + remaining * 3600)
    variants = destination_suite(config, r3)
    pilot = json.loads(Path(config["development_pilot"]).read_text())
    # estimate_hours covers one fit per GP weighting; this contract fits one per arm
    estimate = estimate_hours(variants, dev, budget, ctxs["baseline"]["folds"], pilot) * len(ARMS) / len(WEIGHTINGS)
    if estimate > remaining:
        raise RuntimeError(f"Estimate {estimate:.3f} h exceeds the remaining {remaining:.3f} h")
    for ctx in ctxs.values():
        ctx["checkpoints"].mkdir(parents=True)
        ctx["pretraining_dir"].mkdir()
    result = {"created_at": datetime.now(timezone.utc).isoformat(), **provenance(args.config, config), "config": config,
              "portal_manifest_sha256": digest(Path(config["portal_dir"]) / "manifest.json"),
              "portal_features_sha256": portal["outputs"]["example_features.jsonl"]["sha256"],
              "status": "running", "prior_development_hours": consumed, "estimated_hours_with_2x_margin": estimate,
              "suite": {v: list(s) for v, s in variants.items()}, "fits": [],
              "pretraining": [], "test_2025_evaluated": False}

    def account(status):
        result["status"] = status
        result["pretraining"] = [item for arm in ARMS for item in ctxs[arm]["pretraining_reports"]]
        result["elapsed_seconds"] = time.perf_counter() - started
        result["development_device_hours"] = result["elapsed_seconds"] / 3600
        result["cumulative_development_hours"] = consumed + result["development_device_hours"]
        write_json(args.output_dir / "run.json", result)
        if result["cumulative_development_hours"] > budget["development_device_hours"]:
            raise RuntimeError("Development compute budget exhausted")

    def log(fit):
        result["fits"].append(fit)
        print(f"{fit['variant']} {fit['arm']} {fit['year']} s{fit['seed']}: "
              f"S={fit['metrics']['primary_rate_score']:.4f} duration={fit['duration']}", flush=True)

    try:
        account("running")
        for arm in ARMS:
            arm_fits(ctxs[arm], dev, variants, arm, log, account)
            result[f"{arm}_predictions_sha256"] = digest(ctxs[arm]["output"] / "predictions.jsonl")
            done = ARMS[:ARMS.index(arm) + 1]
            check_pretraining([i for a in done for i in ctxs[a]["pretraining_reports"]], done)  # fail early
        account("analyzing")
        result["pretraining_checkpoints_identical_across_arms"] = check_pretraining(result["pretraining"])
        groups = {arm: r3_predictions(ctxs[arm]["output"]) for arm in ARMS}
        analysis = report(config, dev, ctxs["baseline"]["folds"], r3, variants, groups,
                          r3_predictions(Path(config["development_run"]).parent), result["fits"], features, rows)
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
    account("complete")
    print(f"Portal ablation complete: {result['development_device_hours']:.3f} CPU hours; cumulative "
          f"{result['cumulative_development_hours']:.3f}", flush=True)


def run_verify(args):
    config, dev, budget, manifest, rows, r3, prior = load_inputs(args.config)
    run_path = args.output_dir / "run.json"
    result = json.loads(run_path.read_text())
    if result["status"] != "complete" or any(result[k] != v for k, v in provenance(args.config, config).items()):
        raise ValueError("Run is incomplete or its contract, inputs or code changed")
    torch.set_num_threads(dev["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    ctxs, portal, features = contexts(config, dev, budget, manifest, rows, r3, args.output_dir, None)
    if portal["outputs"]["example_features.jsonl"]["sha256"] != result["portal_features_sha256"]:
        raise ValueError("Portal features changed")
    variants = destination_suite(config, r3)
    if {v: list(s) for v, s in variants.items()} != result["suite"]:
        raise ValueError("Suite differs from the recorded run")
    groups = {}
    for arm in ARMS:
        if digest(ctxs[arm]["output"] / "predictions.jsonl") != result[f"{arm}_predictions_sha256"]:
            raise ValueError(f"{arm} predictions changed")
        groups[arm] = r3_predictions(ctxs[arm]["output"])
    expected = sum(len(dev["development_years"]) * (1 if s[0] == "ridge" else len(dev["seeds"])) for s in variants.values())
    counts = {arm: sum(f["arm"] == arm for f in result["fits"]) for arm in ARMS}
    if counts != {arm: expected for arm in ARMS}:
        raise ValueError(f"Fit counts differ from the suite: {counts}")
    for fit in result["fits"]:
        arm, year = fit["arm"], fit["year"]
        ctx = ctxs[arm]
        heldout = ctx["folds"][year]["part"]["heldout"]
        records = groups[arm][(fit["variant"], fit["configuration_index"], year)][fit["seed"]]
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
        width = BASE_WIDTH + len(ARM_COLUMNS[arm][1])
        if type(pre) is not RatePreprocessor or len(pre.destination_mean) != width or saved["duration"] != fit["duration"]:
            raise ValueError(f"{fit['checkpoint']}: preprocessor, destination width or duration differs")
        if ([r["example_id"] for r in records] != [r["example_id"] for r in heldout]
                or not np.array_equal(rates, [r["rates"] for r in records])
                or not np.array_equal(games, [r["games"] for r in records])
                or score(heldout, rates, games, ctx["folds"][year]["scales"]) != fit["metrics"]):
            raise ValueError(f"{fit['variant']} {arm} {year} s{fit['seed']}: predictions or scores differ")
    for item in result["pretraining"]:
        if digest(item["checkpoint"]) != item["checkpoint_sha256"]:
            raise ValueError(f"Pretraining checkpoint changed: {item['checkpoint']}")
    if check_pretraining(result["pretraining"]) != result["pretraining_checkpoints_identical_across_arms"]:
        raise ValueError("Pretraining checkpoint count changed")
    by_arm = {arm: {item["checkpoint_sha256"] for item in result["pretraining"] if item["arm"] == arm} for arm in ARMS}
    if any(f["kind"] == "rates_pretrained" and not {f["pretraining_checkpoint_sha256"],
                                                     f["inner_pretraining_checkpoint_sha256"]} <= by_arm[f["arm"]]
           for f in result["fits"]):
        raise ValueError("A pretrained fine-tune does not link to its arm's pretraining checkpoints")
    analysis = report(config, dev, ctxs["baseline"]["folds"], r3, variants, groups,
                      r3_predictions(Path(config["development_run"]).parent), result["fits"], features, rows)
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
    lines = ["# Destination portal-movement ablation", "",
             "S on the frozen R3 held-out cohort (lower is better); arm - baseline. 2025 was not evaluated.", "",
             "| Variant | Arm | baseline | arm | difference | 2023 / 2024 | Athlete 95% | Destination 95% |",
             "| --- | --- | ---: | ---: | ---: | --- | --- | --- |"]
    for v, item in sorted(analysis["scores"].items(), key=lambda kv: kv[1]["baseline"]["selection_score"]):
        for arm in ARMS[1:]:
            c = analysis["comparisons"][f"{v}:{arm}_minus_baseline"]
            a, d = (c["intervals"][g]["interval_95_percentile"] for g in ("athlete", "destination"))
            years = " / ".join(f"{x:+.4f}" for x in c["by_year"].values())
            lines.append(f"| {v} | {arm} | {item['baseline']['selection_score']:.4f} | {item[arm]['selection_score']:.4f} | "
                         f"{c['difference']:+.4f} | {years} | [{a[0]:+.4f}, {a[1]:+.4f}] | [{d[0]:+.4f}, {d[1]:+.4f}] |")
    lines += ["", f"Decisions ({DECISION_ARM} arm): {json.dumps(analysis['decisions'])}",
              f"Champion: {json.dumps(analysis['champion'])}"]
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "verify"))
    parser.add_argument("--config", type=Path, default=Path("config/regular_season_rates_portal.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/regular_season_rates/portal"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        (run if args.mode == "run" else run_verify)(args)


if __name__ == "__main__":
    main()
