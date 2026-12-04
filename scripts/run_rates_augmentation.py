"""Frozen Stage 3 GRU augmentation experiment on 2023/2024 only; 2025 stays sealed."""

import argparse
import json
import math
import platform
import time
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import sklearn
import torch
from threadpoolctl import threadpool_limits

import rate_history_augmentation as augmentation
import rate_models as models
import run_rates as rates
import run_rates_gru_tuning as tuning
from phase2_models import digest, is_player_parameter
from run_rates_r4 import intervals, normalized, r3_predictions, raw_errors, seed_arrays, slice_score


CONFIG = Path("config/regular_season_rates_augmentation.json")
ARMS = ("reference", "history_truncation", "input_noise", "expanded_pretraining")
TRANSFER_POLICIES = ("none", "truncate", "noise", "none")
FINE_SETTINGS = {"hidden_size": 48, "learning_rate": 0.0003, "weight_decay": 0.1,
                 "encoder_learning_rate_multiplier": 0.1}
PRE_SETTINGS = {"hidden_size": 48, "learning_rate": 0.0003, "weight_decay": 0.01}
SCRIPTS = [Path(__file__)] + [Path(__file__).with_name(n) for n in (
    "rate_history_augmentation.py", "run_rates_gru_tuning.py", "run_rates.py", "rate_models.py",
    "phase2_models.py", "run_rates_r4.py", "run_phase5.py")]


def validate_config(config):
    if (config["status"] != "frozen" or config["development_years"] != [2023, 2024]
            or config["seeds"] != [0, 1, 2] or config["arms"] != list(ARMS)
            or config["fine_tuning_settings"] != FINE_SETTINGS or config["pretraining_settings"] != PRE_SETTINGS
            or config["truncation_probability"] != augmentation.TRUNCATION_PROBABILITY
            or config["log_noise_sd"] != augmentation.LOG_NOISE_SD
            or config["expanded_pretraining"] != {"exposures_per_epoch": 2, "augmented_probability": 0.5}
            or config["pilot_epochs"] != 5 or config["bootstrap"] != {
                "repetitions": 1000, "groupings": ["athlete", "destination"]}):
        raise ValueError("Requires the frozen four-arm Stage 3 contract with unchanged settings")


def load_inputs(config_path):
    config = json.loads(config_path.read_text())
    validate_config(config)
    for path, expected in config["pinned_inputs"].items():
        if digest(path) != expected:
            raise ValueError(f"Pinned Stage 3 input changed: {path}")
    dev = json.loads(Path(config["development_config"]).read_text())
    budget = json.loads(Path(config["budget_contract"]).read_text())["compute_budget"]
    manifest, rows = models.load_dataset(dev["dataset_dir"], dev["dataset_version"])
    if any(r["outcome_year"] >= 2025 or r["outcome_label_reserved"] for r in rows.values()):
        raise ValueError("Reserved outcomes reached development code")
    r3 = json.loads(Path(config["development_run"]).read_text())
    tuned = json.loads(Path(config["tuning_run"]).read_text())
    report = json.loads(Path(config["tuning_run"]).with_name("report.json").read_text())
    prior = json.loads(Path(config["prior_run"]).read_text())
    for run in (r3, tuned, prior):
        if run["status"] != "complete" or run["test_2025_evaluated"] is not False:
            raise ValueError("Incomplete source run or reserved test already evaluated")
    if (r3["config"] != dev or r3["dataset_manifest_sha256"] != digest(Path(dev["dataset_dir"]) / "manifest.json")
            or r3["flat_sha256"] != manifest["outputs"]["flat.jsonl"]["sha256"]
            or report["decisions"]["gru_pretrained_h3_player"] != {"adopted": True, "configuration_index": 8}
            or tuned["config"]["grid"]["candidates"][8] != {"base": 2, "name": "encoder_lr_decay", "settings": FINE_SETTINGS}
            or dev["neural"]["gru"][2] != PRE_SETTINGS):
        raise ValueError("Stage 3 must use the verified rates-v2 c8 fine-tune and base-c2 encoder recipe")
    for path, expected in r3["scripts"].items():
        if digest(Path(__file__).with_name(Path(path).name)) != expected:
            raise ValueError(f"Historical training implementation changed: {path}")
    for directory, source in ((Path(config["development_run"]).parent, r3), (Path(config["tuning_run"]).parent, tuned)):
        verification = json.loads((directory / "verification.json").read_text())
        if verification["run_sha256"] != digest(directory / "run.json") or verification["test_2025_evaluated"]:
            raise ValueError("Historical verification is not bound to its source run")
    return config, dev, budget, manifest, rows, r3, tuned, prior


def context(config, dev, budget, manifest, rows):
    ctx = tuning.contexts(manifest, rows, dev)
    return {**ctx, "budget": budget, "deadline": None}


def encoders(config, dev, r3, ctx):
    result = {}
    for record in r3["pretraining"]:
        if record["family"] != "gru" or record["configuration_index"] != 2:
            continue
        path = Path(record["checkpoint"])
        if digest(path) != record["checkpoint_sha256"]:
            raise ValueError(f"Historical encoder checkpoint changed: {path}")
        saved = torch.load(path, weights_only=True)
        pre, transform = rates.neural_transforms(ctx, record["year"], record["internal"], 3, False, "rates")
        if (saved["settings"] != PRE_SETTINGS or saved["family"] != "gru"
                or saved["preprocessing"] != pre.metadata() or saved["targets"] != transform.metadata()
                or saved["duration"] != record["duration"]):
            raise ValueError("Historical encoder settings, duration or transforms differ")
        key = (record["year"], "inner" if record["internal"] else "outer", record["seed"])
        if key in result:
            raise ValueError("Duplicate historical encoder")
        result[key] = ({k: v for k, v in saved["state_dict"].items() if is_player_parameter(k)}, record)
    if len(result) != 12:
        raise ValueError("Expected exactly twelve base-c2 GRU encoder boundaries/seeds")
    return result


def provenance(config_path, config):
    return {"config_sha256": digest(config_path), "scripts": {str(p): digest(p) for p in SCRIPTS},
            "prior_run_sha256": digest(config["prior_run"]),
            "versions": {"python": platform.python_version(), "numpy": np.__version__,
                         "torch": torch.__version__, "sklearn": sklearn.__version__}}


def estimate(config, budget, ctx, measurements):
    timings = {r["policy"]: r["seconds"] / r["optimizer_steps"] for r in measurements}
    seconds = 0.0
    for policy in TRANSFER_POLICIES:
        for fold in ctx["folds"].values():
            steps = sum(math.ceil(len(models.supervised(fold["part"][n])) / budget["batch_size"])
                        for n in ("internal_transfer_train", "transfer_train"))
            seconds += 3 * steps * budget["max_transfer_epochs"] * timings[policy]
    for fold in ctx["folds"].values():
        for prefix in ("", "internal_"):
            steps = sum(math.ceil(2 * len(models.supervised(fold["part"][prefix + n])) / budget["batch_size"])
                        for n in ("pretraining_duration_train", "pretraining"))
            seconds += 3 * steps * budget["max_pretraining_epochs"] * timings["pretraining_views"]
    return 2 * seconds / 3600


def pilot(args):
    config, dev, budget, manifest, rows, r3, _, prior = load_inputs(args.config)
    if args.output_dir.exists():
        raise FileExistsError("Use a new pilot directory")
    args.output_dir.mkdir(parents=True)
    result = {**provenance(args.config, config), "status": "running", "measurements": [],
              "test_2025_evaluated": False}
    started = time.perf_counter()
    consumed = r3["cumulative_pilot_hours"]
    if args.prior_pilot:
        previous = json.loads(args.prior_pilot.read_text())
        if (previous["status"] not in ("complete", "failed") or previous["test_2025_evaluated"]
                or previous["prior_run_sha256"] != result["prior_run_sha256"]):
            raise ValueError("Prior pilot must follow the same sealed development ledger")
        consumed = max(consumed, previous["cumulative_pilot_hours"])
    result.update(prior_pilot_sha256=digest(args.prior_pilot) if args.prior_pilot else None,
                  prior_pilot_hours=consumed)
    deadline = started + (budget["pilot_device_hours"] - consumed) * 3600
    try:
        if time.perf_counter() >= deadline:
            raise RuntimeError("Pilot compute budget exhausted before training")
        ctx = context(config, dev, budget, manifest, rows)
        for policy in augmentation.POLICIES:
            part = ctx["folds"][2024]["part"]
            training = part["internal_transfer_train"] if policy != "pretraining_views" else part["pretraining_duration_train"]
            pre = models.RatePreprocessor().fit(part["pretraining_duration_train"], [], 3, False)
            transform = models.TargetTransform().fit(part["pretraining_duration_train"], "rates", 14)
            _, log = augmentation.train(PRE_SETTINGS if policy == "pretraining_views" else FINE_SETTINGS,
                                        pre, transform, training, 0, 5, budget, dev["loss"]["target_weights"],
                                        policy=policy, deadline=deadline)
            result["measurements"].append({"policy": policy, **{k: log[k] for k in (
                "seconds", "optimizer_steps", "parameters", "unique_supervised_rows", "supervised_rows")}})
        result["estimated_hours_with_2x_margin"] = estimate(config, budget, ctx, result["measurements"])
        if result["estimated_hours_with_2x_margin"] > budget["development_device_hours"] - prior["cumulative_development_hours"]:
            raise RuntimeError("Pilot estimate exceeds the remaining development budget")
        result["status"] = "complete"
    except BaseException as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        result["elapsed_seconds"] = time.perf_counter() - started
        result["cumulative_pilot_hours"] = consumed + result["elapsed_seconds"] / 3600
        if result["cumulative_pilot_hours"] > budget["pilot_device_hours"]:
            result.update(status="failed", error="Pilot compute budget exhausted")
        rates.write_json(args.output_dir / "pilot.json", result)
    if result["status"] != "complete":
        raise RuntimeError(result["error"])
    print(f"Pilot complete; 2x development ceiling {result['estimated_hours_with_2x_margin']:.3f} CPU hours")


def report(config, dev, ctx, fits, groups):
    cohorts = {y: [r for r in ctx["folds"][y]["part"]["heldout"] if models.rate_pair(r)] for y in (2023, 2024)}
    folds = {y: {"rows": cohorts[y]} for y in cohorts}
    errors = {arm: {y: normalized(cohorts[y], seed_arrays(groups, arm, 0, y, cohorts[y]),
                                 ctx["folds"][y]["scales"]["all_accepted"]["outer"]) for y in cohorts} for arm in ARMS}
    variants = {}
    for arm in ARMS:
        by_year = {}
        for y in cohorts:
            selected = [f for f in fits if f["variant"] == arm and f["year"] == y]
            if len(selected) != 3 or sorted(f["seed"] for f in selected) != [0, 1, 2]:
                raise ValueError("Missing or duplicate seed fit")
            by_year[str(y)] = {"mean_score": slice_score(cohorts[y], errors[arm][y]),
                               "seed_scores": [f["metrics"]["primary_rate_score"] for f in selected],
                               "durations": [f["duration"] for f in selected],
                               "raw": raw_errors(cohorts[y], seed_arrays(groups, arm, 0, y, cohorts[y])),
                               "games_mae": float(np.mean([f["metrics"]["games_played"]["mae"] for f in selected])),
                               "sensitivity_score": float(np.mean([f["metrics"]["sensitivity"][
                                   "excluding_numerator_disagreement"]["primary_rate_score"] for f in selected]))}
        variants[arm] = {"by_year": by_year, "score": float(np.mean([r["mean_score"] for r in by_year.values()]))}
    eligible = []
    for arm in ARMS[1:]:
        yearly = {str(y): variants[arm]["by_year"][str(y)]["mean_score"] - variants["reference"]["by_year"][str(y)]["mean_score"] for y in cohorts}
        paired = intervals(folds, {y: errors["reference"][y].mean(axis=1) for y in cohorts},
                           {y: errors[arm][y].mean(axis=1) for y in cohorts}, config["bootstrap"])
        adoptable = all(d < 0 for d in yearly.values()) and all(
            paired[g]["interval_95_percentile"][1] < 0 for g in config["bootstrap"]["groupings"])
        variants[arm]["comparison"] = {"difference": variants[arm]["score"] - variants["reference"]["score"],
                                       "by_year": yearly, "intervals": paired, "eligible": adoptable}
        if adoptable:
            eligible.append(arm)
    winner = min(eligible, key=lambda a: variants[a]["score"]) if eligible else "reference"
    return {"variants": variants, "selected_arm": winner, "test_2025_evaluated": False,
            "candidate_accounting": {"this_round_arms": 4, "new_arms": 3, "prior_gru_distinct_settings": 12,
                                      "boosted_tree_settings_per_variant": 3},
            "interpretation": "Repeated development selection; paired intervals exclude selection/tuning uncertainty. No new real player labels; expanded pretraining adds augmented exposures."}


def write_summary(path, result):
    lines = ["# Stage 3 fixed GRU augmentation experiment", "", "Lower S is better; mean seed errors, not an ensemble. 2025 remains sealed.", "",
             "| Arm | 2023 | 2024 | S | Eligible |", "| --- | ---: | ---: | ---: | --- |"]
    for name, arm in result["variants"].items():
        lines.append(f"| {name} | {arm['by_year']['2023']['mean_score']:.4f} | {arm['by_year']['2024']['mean_score']:.4f} | {arm['score']:.4f} | {arm.get('comparison', {}).get('eligible', 'reference')} |")
    lines += ["", f"Selected arm: `{result['selected_arm']}`.", "", result["interpretation"]]
    path.write_text("\n".join(lines) + "\n")


def run(args):
    config, dev, budget, manifest, rows, r3, tuned, prior = load_inputs(args.config)
    pilot_result = json.loads(args.pilot.read_text())
    current = provenance(args.config, config)
    if pilot_result["status"] != "complete" or any(pilot_result[k] != v for k, v in current.items()):
        raise ValueError("Pilot implementation, environment or inputs changed")
    consumed = prior["cumulative_development_hours"]
    if args.prior_failed_run:
        failed = json.loads(args.prior_failed_run.read_text())
        if (failed["status"] != "failed" or failed["config_sha256"] != current["config_sha256"]
                or failed["prior_run_sha256"] != current["prior_run_sha256"]
                or failed["test_2025_evaluated"] is not False):
            raise ValueError("Retry must carry a failed run of this contract")
        consumed = max(consumed, failed["cumulative_development_hours"])
    remaining = budget["development_device_hours"] - consumed
    if pilot_result["estimated_hours_with_2x_margin"] > remaining:
        raise RuntimeError("Insufficient development compute remains")
    if args.output_dir.exists():
        raise FileExistsError("Use a new development directory")
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "checkpoints").mkdir()
    (args.output_dir / "pretraining").mkdir()
    result = {**current, "status": "running", "config": config, "fits": [], "pretraining": [],
              "prior_development_hours": consumed, "pilot_sha256": digest(args.pilot),
              "cumulative_pilot_hours": pilot_result["cumulative_pilot_hours"],
              "prior_failed_run_sha256": digest(args.prior_failed_run) if args.prior_failed_run else None,
              "test_2025_evaluated": False}
    started = time.perf_counter()

    def account(status):
        result.update(status=status, elapsed_seconds=time.perf_counter() - started)
        result["development_device_hours"] = result["elapsed_seconds"] / 3600
        result["cumulative_development_hours"] = consumed + result["development_device_hours"]
        if result["cumulative_development_hours"] > budget["development_device_hours"]:
            result["status"] = "failed"
            rates.write_json(args.output_dir / "run.json", result)
            raise RuntimeError("Development compute budget exhausted")
        rates.write_json(args.output_dir / "run.json", result)

    account("running")
    try:
        ctx = context(config, dev, budget, manifest, rows)
        ctx.update(checkpoints=args.output_dir / "checkpoints", pretraining_dir=args.output_dir / "pretraining",
                   deadline=started + remaining * 3600)
        base_encoders = encoders(config, dev, r3, ctx)
        reference = r3_predictions(Path(config["tuning_run"]).parent)
        with (args.output_dir / "predictions.jsonl").open("w") as stream:
            ctx["stream"] = stream
            for arm, policy in zip(ARMS, TRANSFER_POLICIES):
                for year in (2023, 2024):
                    heldout = ctx["folds"][year]["part"]["heldout"]
                    for seed in (0, 1, 2):
                        sources = {stage: base_encoders[(year, stage, seed)] for stage in ("inner", "outer")}
                        if arm == "expanded_pretraining":
                            sources = {}
                            with patch.object(rates, "train", partial(augmentation.train, policy="pretraining_views")):
                                for stage in ("inner", "outer"):
                                    state, record = rates.pretrain(ctx, "gru", 2, PRE_SETTINGS, year, stage == "inner", seed)
                                    result["pretraining"].append(record)
                                    sources[stage] = (state, record)
                        with patch.object(tuning, "train", partial(augmentation.train, policy=policy)):
                            fit, prediction, games = tuning.neural_fit(ctx, arm, "rates_pretrained", False, 0,
                                                                      FINE_SETTINGS, year, seed, sources)
                        if arm == "reference":
                            original = reference[("gru_pretrained_h3_player", 8, year)][seed]
                            prior_fit, = [f for f in tuned["fits"] if f["variant"] == "gru_pretrained_h3_player"
                                          and f["configuration_index"] == 8 and f["year"] == year and f["seed"] == seed]
                            if ([r["example_id"] for r in original] != [r["example_id"] for r in heldout]
                                    or not np.array_equal(prediction, [r["rates"] for r in original])
                                    or not np.array_equal(games, [r["games"] for r in original])
                                    or fit["duration"] != prior_fit["duration"]):
                                raise ValueError("Reference must reproduce the adopted tuned GRU exactly")
                        result["fits"].append(fit)
                        account("running")
                        print(f"Completed {arm} {year} seed {seed}", flush=True)
        groups = r3_predictions(args.output_dir)
        analysis = report(config, dev, ctx, result["fits"], groups)
        rates.write_json(args.output_dir / "report.json", analysis)
        write_summary(args.output_dir / "summary.md", analysis)
        result.update(report_sha256=digest(args.output_dir / "report.json"),
                      predictions_sha256=digest(args.output_dir / "predictions.jsonl"))
        account("complete")
    except BaseException as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        account("failed")
        raise


def verify(args):
    config, dev, budget, manifest, rows, r3, tuned, prior = load_inputs(args.config)
    result = json.loads((args.output_dir / "run.json").read_text())
    if result["status"] != "complete" or any(result[k] != v for k, v in provenance(args.config, config).items()):
        raise ValueError("Run provenance or environment changed")
    if (result["predictions_sha256"] != digest(args.output_dir / "predictions.jsonl")
            or result["report_sha256"] != digest(args.output_dir / "report.json")
            or len(result["fits"]) != 24 or len(result["pretraining"]) != 12):
        raise ValueError("Changed predictions/report or incorrect fit count")
    ctx = context(config, dev, budget, manifest, rows)
    historical = encoders(config, dev, r3, ctx)
    lineage = {item[1]["checkpoint_sha256"]: key for key, item in historical.items()}
    for record in result["pretraining"]:
        if digest(record["checkpoint"]) != record["checkpoint_sha256"]:
            raise ValueError("Expanded-pretraining checkpoint hash changed")
        saved = torch.load(record["checkpoint"], weights_only=True)
        year, internal, seed = record["year"], record["internal"], record["seed"]
        prefix = "internal_" if internal else ""
        pre, transform = rates.neural_transforms(ctx, year, internal, 3, False, "rates")
        part = ctx["folds"][year]["part"]
        corpus = rates.corpus_summary(part[prefix + "pretraining"], part["heldout"])
        duration_train = rates.corpus_summary(part[prefix + "pretraining_duration_train"], part["heldout"])
        duration_validation = rates.corpus_summary(part[prefix + "pretraining_duration_validation"], part["heldout"])
        if (record["corpus"] != corpus or record["boundary_exclusive"] != year - int(internal)
                or record["duration_train"] != duration_train or record["duration_validation"] != duration_validation
                or record["settings"] != PRE_SETTINGS or saved["family"] != "gru"
                or record["configuration_index"] != 2
                or record["duration"] != record["selector_training"]["best_epoch"]
                or record["selector_training"]["augmentation_policy"] != "pretraining_views"
                or record["selector_training"]["supervised_rows"] != 2 * duration_train["supervised_rows"]
                or record["selector_training"]["unique_supervised_rows"] != duration_train["supervised_rows"]
                or saved["settings"] != PRE_SETTINGS or saved["duration"] != record["duration"]
                or saved["preprocessing"] != pre.metadata() or saved["targets"] != transform.metadata()
                or record["refit_training"]["augmentation_policy"] != "pretraining_views"
                or record["refit_training"]["supervised_rows"] != 2 * corpus["supervised_rows"]
                or record["refit_training"]["unique_supervised_rows"] != corpus["supervised_rows"]
                or record["refit_training"]["epochs"] != record["duration"]):
            raise ValueError("Expanded-pretraining lineage, transforms or exposure count differ")
        lineage[record["checkpoint_sha256"]] = (year, "inner" if internal else "outer", seed)
    groups = r3_predictions(args.output_dir)
    reference = r3_predictions(Path(config["tuning_run"]).parent)
    expected_groups = {(arm, 0, year) for arm in ARMS for year in (2023, 2024)}
    if set(groups) != expected_groups or any(set(g) != {0, 1, 2} for g in groups.values()):
        raise ValueError("Prediction groups differ from the fixed development suite")
    seen = set()
    for fit in result["fits"]:
        arm, year, seed = fit["variant"], fit["year"], fit["seed"]
        key = (arm, year, seed)
        if key in seen or arm not in ARMS or year not in (2023, 2024) or seed not in (0, 1, 2):
            raise ValueError("Unexpected or duplicate fit")
        seen.add(key)
        if digest(fit["checkpoint"]) != fit["checkpoint_sha256"]:
            raise ValueError("Transfer checkpoint hash changed")
        saved = torch.load(fit["checkpoint"], weights_only=True)
        pre, transform = rates.neural_transforms(ctx, year, False, 3, False, "rates")
        heldout = ctx["folds"][year]["part"]["heldout"]
        if (saved["settings"] != FINE_SETTINGS or saved["duration"] != fit["duration"]
                or saved["family"] != "gru" or saved["kind"] != "rates_pretrained"
                or saved["history"] != 3 or saved["context"] is not False
                or saved["preprocessing"] != pre.metadata() or saved["targets"] != transform.metadata()
                or fit["duration"] != fit["inner_training"]["best_epoch"]
                or fit["inner_training"]["augmentation_policy"] != TRANSFER_POLICIES[ARMS.index(arm)]
                or fit["outer_training"]["augmentation_policy"] != TRANSFER_POLICIES[ARMS.index(arm)]
                or fit["outer_training"]["epochs"] != fit["duration"]):
            raise ValueError("Transfer settings, transforms or duration differ")
        for field, stage in (("pretraining_checkpoint_sha256", "outer"), ("inner_pretraining_checkpoint_sha256", "inner")):
            if lineage.get(fit[field]) != (year, stage, seed):
                raise ValueError("Fine-tune does not link to the required pretraining boundary/seed")
            pool = result["pretraining"] if arm == "expanded_pretraining" else [r[1] for r in historical.values()]
            if fit[field] not in {r["checkpoint_sha256"] for r in pool}:
                raise ValueError("Fine-tune uses the wrong pretraining arm")
        model = models.build_network(FINE_SETTINGS, pre.features(heldout[:1]), "gru")
        model.load_state_dict(saved["state_dict"])
        prediction, games = models.predict_rates(model, pre, transform, heldout)
        records = groups[(arm, 0, year)][seed]
        if ([r["example_id"] for r in records] != [r["example_id"] for r in heldout]
                or not np.array_equal(prediction, [r["rates"] for r in records])
                or not np.array_equal(games, [r["games"] for r in records])
                or rates.score(heldout, prediction, games, ctx["folds"][year]["scales"]) != fit["metrics"]):
            raise ValueError("Reloaded checkpoint does not reproduce development predictions/scores")
        if arm == "reference":
            original = reference[("gru_pretrained_h3_player", 8, year)][seed]
            original_fit, = [f for f in tuned["fits"] if f["variant"] == "gru_pretrained_h3_player"
                            and f["configuration_index"] == 8 and f["year"] == year and f["seed"] == seed]
            if (fit["duration"] != original_fit["duration"]
                    or [r["example_id"] for r in original] != [r["example_id"] for r in heldout]
                    or not np.array_equal(prediction, [r["rates"] for r in original])
                    or not np.array_equal(games, [r["games"] for r in original])):
                raise ValueError("Reference no longer reproduces the adopted tuned GRU")
    analysis = report(config, dev, ctx, result["fits"], groups)
    if json.loads(json.dumps(analysis)) != json.loads((args.output_dir / "report.json").read_text()):
        raise ValueError("Report and adoption decision do not reproduce")
    rates.write_json(args.output_dir / "verification.json", {
        "run_sha256": digest(args.output_dir / "run.json"), "report_sha256": result["report_sha256"],
        "fits_verified": 24, "pretraining_verified": 12, "predictions_masks_scores_report_reproduced": True,
        "test_2025_evaluated": False})
    print("Verified 24 transfer fits, 12 pretraining checkpoints, and the full report; 2025 remains sealed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pilot", "run", "verify"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--prior-failed-run", type=Path)
    parser.add_argument("--prior-pilot", type=Path, help="Carry cumulative use from a failed/repeated pilot")
    args = parser.parse_args()
    if args.mode == "run" and args.pilot is None:
        parser.error("run requires --pilot")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        {"pilot": pilot, "run": run, "verify": verify}[args.mode](args)


if __name__ == "__main__":
    main()
