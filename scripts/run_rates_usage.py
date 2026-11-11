"""Prior-season workload-share ablation (pre-R5) under config/regular_season_rates_usage.json.

`run` refits every R3-selected rate-output variant (except persistence and the totals controls) at its R3
configuration in two arms: `baseline` (rates-v1 inputs, R3 code path unchanged) and `share` (usage-v1 inputs:
each history slot adds count_share and yards_share). Each arm has its own checkpoints and predictions. The
only difference between arms is the preprocessor class the R3 runner instantiates, which reads 5 or 7 fields
per slot. `verify` reloads every checkpoint and recomputes the report. 2025 is never touched.
"""

import argparse
import contextlib
import json
import math
import pickle
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import rate_models
import run_rates
from phase2_models import POSITIONS, digest, moments
from rate_models import RatePreprocessor, build_network, position_indices, predict_rates, predict_tabular, rate_pair
from run_rates import VARIANTS, fold_data, mean_by_position, neural_transforms, score, tabular_transforms, write_json
from run_rates_gp_weighting import estimate_hours, load_inputs, suite
from run_rates_r4 import intervals, normalized, r3_predictions, seed_arrays, slice_score

HERE = Path(__file__)
SCRIPTS = [HERE] + [HERE.with_name(n) for n in ("run_rates.py", "rate_models.py", "phase2_models.py",
                                                 "run_rates_r4.py", "run_rates_gp_weighting.py", "run_phase5.py")]
ARMS = ("baseline", "share")
SHARE_FIELDS = 7  # rates-v1's five fields, then count_share and yards_share


# ---------- share inputs ----------

class SharePreprocessor(RatePreprocessor):
    """RatePreprocessor reading `fields` values per slot; with fields=5 it reproduces RatePreprocessor exactly."""

    fields = SHARE_FIELDS

    def fit(self, player_rows, transfer_rows, history_length, context):
        if history_length not in (1, 3):
            raise ValueError("History must contain one or three calendar seasons")
        self.history_length, self.context = history_length, context
        width = self.fields * history_length
        self.mean, self.scale = [], []
        for position in POSITIONS:
            selected = [r for r in player_rows if r["position"] == position]
            values = np.array([r["history"][-width:] for r in selected], dtype=float)
            masks = np.array([r["history_mask"][-width:] for r in selected])
            mean, scale = moments(values, masks)
            self.mean.append(mean)
            self.scale.append(scale)
        self.mean, self.scale = np.array(self.mean), np.array(self.scale)
        self.destination_mean = self.destination_scale = None
        if context:
            self.destination_mean, self.destination_scale = moments(
                np.array([r["destination"] for r in transfer_rows], dtype=float),
                np.array([r["destination_mask"] for r in transfer_rows]))
        self.fit_player_count, self.fit_destination_count = len(player_rows), len(transfer_rows) if context else 0
        return self

    def features(self, rows):
        positions = position_indices(rows)
        fields = self.fields
        length, width = self.history_length, fields * self.history_length
        values = np.array([r["history"][-width:] for r in rows], dtype=float)
        masks = np.array([r["history_mask"][-width:] for r in rows])
        scaled = np.where(masks, (values - self.mean[positions]) / self.scale[positions], 0)
        sequence = np.concatenate((scaled.reshape(-1, length, fields), masks.reshape(-1, length, fields),
                                   np.array([r["roster_present"][-length:] for r in rows])[:, :, None],
                                   np.array([r["roster_verified"][-length:] for r in rows])[:, :, None],
                                   np.array([r["season_offsets"][-length:] for r in rows])[:, :, None]), axis=2)
        player = np.concatenate((sequence.reshape(len(rows), -1), np.eye(4)[positions]), axis=1)
        destination = np.empty((len(rows), 0))
        if self.context:
            values = np.array([r["destination"] for r in rows], dtype=float)
            observed = np.array([r["destination_mask"] for r in rows])
            destination = np.concatenate((np.where(observed, (values - self.destination_mean) /
                                                   self.destination_scale, 0), observed), axis=1)
        return {"player": player.astype(np.float32), "sequence": sequence.astype(np.float32),
                "destination": destination.astype(np.float32), "positions": positions,
                "missing": ~masks.any(axis=1)}

    def metadata(self):
        return {**super().metadata(), "fields": self.fields}


def base_view(row):
    """A usage-v1 row with the two share fields dropped from every slot."""
    base = rate_models.FIELDS
    keep = [i for i in range(3 * SHARE_FIELDS) if i % SHARE_FIELDS < base]
    return {**row, "history": [row["history"][i] for i in keep], "history_mask": [row["history_mask"][i] for i in keep]}


def load_usage(config, base_rows):
    """Hash-verified usage-v1 rows (reserved outcomes dropped); dropping the shares must reproduce rates-v1."""
    directory = Path(config["dataset_dir"])
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["dataset_version"] != config["dataset_version"]:
        raise ValueError(f"Expected {config['dataset_version']}, found {manifest['dataset_version']}")
    if digest(directory / "flat.jsonl") != manifest["outputs"]["flat.jsonl"]["sha256"]:
        raise ValueError("Usage dataset hash does not match its manifest")
    rows = {}
    for line in (directory / "flat.jsonl").open():
        row = json.loads(line)
        if row["outcome_label_reserved"]:
            continue
        if len(row["history"]) != 3 * SHARE_FIELDS or len(row["history_mask"]) != 3 * SHARE_FIELDS:
            raise ValueError(f"{row['example_id']}: history is not 3 x {SHARE_FIELDS}")
        for value, mask in zip(row["history"], row["history_mask"]):
            if mask != (value is not None) or (mask and not math.isfinite(value)):
                raise ValueError(f"{row['example_id']}: values and masks disagree")
        if base_view(row) != base_rows.get(row["example_id"]):
            raise ValueError(f"{row['example_id']}: dropping the shares does not reproduce rates-v1")
        rows[row["example_id"]] = row
    if rows.keys() != base_rows.keys():
        raise ValueError("Usage-v1 and rates-v1 cover different examples")
    return manifest, rows


@contextlib.contextmanager
def preprocessor(cls):
    """The class the R3 runner instantiates for every transform; restored on exit."""
    if run_rates.RatePreprocessor is not RatePreprocessor:
        raise RuntimeError("Preprocessor is already swapped")
    run_rates.RatePreprocessor = cls
    try:
        yield
    finally:
        run_rates.RatePreprocessor = RatePreprocessor


ARM_PREPROCESSOR = {"baseline": RatePreprocessor, "share": SharePreprocessor}


# ---------- fits ----------

def arm_fits(ctx, dev, variants, arm, log, account):
    """Every suite fit for one arm through the R3 fit functions; pretrained encoders shared by player/destination."""
    encoders = {}
    with preprocessor(ARM_PREPROCESSOR[arm]), (ctx["output"] / "predictions.jsonl").open("w") as ctx["stream"]:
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


# ---------- report ----------

def report(config, dev, folds, r3, variants, groups, r3_groups, fits):
    """Per-arm scores, share - baseline comparisons, baseline reproduction of R3, decisions and champion."""
    years, bootstrap = dev["development_years"], {"repetitions": 1000, "groupings": ["athlete", "destination"]}
    folds = folds["baseline"]  # cohorts, scales and partitions are identical across arms (checked in run)
    cohorts = {y: [r for r in folds[y]["part"]["heldout"] if rate_pair(r)] for y in years}
    scales = {y: folds[y]["scales"]["all_accepted"]["outer"] for y in years}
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
            scores[v][arm] = {
                "by_year": by_year, "selection_score": float(np.mean(list(by_year.values()))),
                "seed_score_std_ddof0": {str(y): float(np.std([f["metrics"]["primary_rate_score"] for f in chosen[y]]))
                                         for y in years},
                "sensitivity_excluding_numerator_disagreement": float(np.mean([np.mean(
                    [f["metrics"]["sensitivity"][VARIANTS[1]]["primary_rate_score"] for f in chosen[y]]) for y in years])),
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
        rowwise = {arm: {y: errors[v][arm][y].mean(axis=1) for y in years} for arm in ARMS}
        comparisons[f"{v}:share_minus_baseline"] = {
            "variant": v,
            "difference": scores[v]["share"]["selection_score"] - scores[v]["baseline"]["selection_score"],
            "by_year": {str(y): scores[v]["share"]["by_year"][str(y)] - scores[v]["baseline"]["by_year"][str(y)]
                        for y in years},
            "intervals": intervals(full, rowwise["baseline"], rowwise["share"], bootstrap),
            "sensitivity_excluding_numerator_disagreement_difference":
                scores[v]["share"]["sensitivity_excluding_numerator_disagreement"]
                - scores[v]["baseline"]["sensitivity_excluding_numerator_disagreement"]}
    decisions = {}
    for v in config["suite"]["decision_variants"]:
        item = comparisons[f"{v}:share_minus_baseline"]
        adopt = (item["difference"] < 0
                 and all(item["intervals"][g]["interval_95_percentile"][1] < 0 for g in bootstrap["groupings"])
                 and all(d < 0 for d in item["by_year"].values()))
        decisions[v] = {"adopted": "share" if adopt else "baseline"}
    r4 = json.loads(Path(config["r4_report"]).read_text())["selection_record"]
    suite_scores = {v: s["selection_score"] for v, s in r4["variants"].items() if "_totals_" not in v}
    adopted = [v for v, d in decisions.items() if d["adopted"] == "share"]
    for v in adopted:
        suite_scores[v] = scores[v]["share"]["selection_score"]
    others = min(s for v, s in suite_scores.items() if v not in adopted)
    winners = [v for v in adopted if suite_scores[v] < others]  # exact ties keep the R4 champion
    champion = min(winners, key=suite_scores.get) if winners else r4["champion"]
    return {"contract_version": config["contract_version"], "test_2025_evaluated": False, "scores": scores,
            "comparisons": comparisons, "baseline_reproduction": reproduction, "decisions": decisions,
            "champion": {"r4": r4["champion"], "after_decision": champion,
                         "adopted_arm": decisions[champion]["adopted"] if champion in decisions else "baseline"}}


# ---------- modes ----------

def provenance(config_path, config):
    return {"config_sha256": digest(config_path), "development_run_sha256": digest(config["development_run"]),
            "prior_run_sha256": digest(config["prior_run"]), "scripts": {str(p): digest(p) for p in SCRIPTS}}


def contexts(config, dev, budget, manifest, rows, r3, output_dir, deadline):
    """One R3-style context per arm; arms share partitions, cohorts and scales."""
    usage_manifest, usage_rows = load_usage(config, rows)
    if usage_manifest["folds"] != manifest["folds"]:
        raise ValueError("Usage-v1 folds differ from rates-v1")
    minimum = manifest["config"]["scale_min_training_rate_pairs"]
    out = {}
    for arm, arm_rows in (("baseline", rows), ("share", usage_rows)):
        out[arm] = {"config": dev, "budget": budget, "minimum": minimum, "transforms": {}, "deadline": deadline,
                    "folds": {y: fold_data(manifest, arm_rows, y, minimum) for y in dev["development_years"]},
                    "output": output_dir / arm, "checkpoints": output_dir / arm / "checkpoints",
                    "pretraining_dir": output_dir / arm / "pretraining", "pretraining_reports": [],
                    "selected_settings": {v: s["settings"] for v, s in r3["selected"].items()}}
    for y in dev["development_years"]:
        a, b = out["baseline"]["folds"][y], out["share"]["folds"][y]
        # identical partitions plus load_usage's base-view equality imply identical targets, cohorts and scales
        if ({k: [r["example_id"] for r in v] for k, v in a["part"].items()}
                != {k: [r["example_id"] for r in v] for k, v in b["part"].items()}):
            raise ValueError(f"{y}: arms differ in partitions")
    return out, usage_manifest


def run(args):
    config, dev, budget, manifest, rows, r3, prior = load_inputs(args.config)
    consumed = prior["cumulative_development_hours"]
    remaining = budget["development_device_hours"] - consumed
    if args.output_dir.exists():
        raise FileExistsError(f"Use a new output directory to preserve previous runs: {args.output_dir}")
    torch.set_num_threads(dev["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    ctxs, usage_manifest = contexts(config, dev, budget, manifest, rows, r3, args.output_dir,
                                    started + remaining * 3600)
    variants = suite(config, r3)
    pilot = json.loads(Path(config["development_pilot"]).read_text())
    # estimate_hours covers three GP weightings; this contract fits two arms
    estimate = estimate_hours(variants, dev, budget, ctxs["baseline"]["folds"], pilot) * len(ARMS) / 3
    if estimate > remaining:
        raise RuntimeError(f"Estimate {estimate:.3f} h exceeds the remaining {remaining:.3f} h")
    for ctx in ctxs.values():
        ctx["checkpoints"].mkdir(parents=True)
        ctx["pretraining_dir"].mkdir()
    result = {"created_at": datetime.now(timezone.utc).isoformat(), **provenance(args.config, config), "config": config,
              "usage_dataset_manifest_sha256": digest(Path(config["dataset_dir"]) / "manifest.json"),
              "usage_flat_sha256": usage_manifest["outputs"]["flat.jsonl"]["sha256"],
              "status": "running", "prior_development_hours": consumed, "estimated_hours_with_2x_margin": estimate,
              "suite": {v: list(s) for v, s in variants.items()}, "fits": [],
              "pretraining": [], "test_2025_evaluated": False}

    def account(status):
        result["status"] = status
        result["pretraining"] = ctxs["baseline"]["pretraining_reports"] + ctxs["share"]["pretraining_reports"]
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
        account("analyzing")
        groups = {arm: r3_predictions(ctxs[arm]["output"]) for arm in ARMS}
        analysis = report(config, dev, {a: c["folds"] for a, c in ctxs.items()}, r3, variants, groups,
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
    account("complete")
    print(f"Usage ablation complete: {result['development_device_hours']:.3f} CPU hours; cumulative "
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
    ctxs, usage_manifest = contexts(config, dev, budget, manifest, rows, r3, args.output_dir, None)
    if usage_manifest["outputs"]["flat.jsonl"]["sha256"] != result["usage_flat_sha256"]:
        raise ValueError("Usage dataset changed")
    variants = suite(config, r3)
    if {v: list(s) for v, s in variants.items()} != result["suite"]:
        raise ValueError("Suite differs from the recorded run")
    groups = {}
    for arm in ARMS:
        if digest(ctxs[arm]["output"] / "predictions.jsonl") != result[f"{arm}_predictions_sha256"]:
            raise ValueError(f"{arm} predictions changed")
        groups[arm] = r3_predictions(ctxs[arm]["output"])
    expected = sum(len(dev["development_years"]) * (1 if s[0] == "ridge" else len(dev["seeds"])) for s in variants.values())
    if len(result["fits"]) != expected * len(ARMS):
        raise ValueError("Fit count differs from the suite")
    for fit in result["fits"]:
        arm, year = fit["arm"], fit["year"]
        ctx = ctxs[arm]
        heldout = ctx["folds"][year]["part"]["heldout"]
        records = groups[arm][(fit["variant"], fit["configuration_index"], year)][fit["seed"]]
        if digest(fit["checkpoint"]) != fit["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint changed: {fit['checkpoint']}")
        with preprocessor(ARM_PREPROCESSOR[arm]):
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
        if not isinstance(pre, ARM_PREPROCESSOR[arm]) or saved["duration"] != fit["duration"]:
            raise ValueError(f"{fit['checkpoint']}: arm preprocessor or duration differs")
        if ([r["example_id"] for r in records] != [r["example_id"] for r in heldout]
                or not np.array_equal(rates, [r["rates"] for r in records])
                or not np.array_equal(games, [r["games"] for r in records])
                or score(heldout, rates, games, ctx["folds"][year]["scales"]) != fit["metrics"]):
            raise ValueError(f"{fit['variant']} {arm} {year} s{fit['seed']}: predictions or scores differ")
    encoders = {item["checkpoint_sha256"] for item in result["pretraining"]}
    for item in result["pretraining"]:
        if digest(item["checkpoint"]) != item["checkpoint_sha256"]:
            raise ValueError(f"Pretraining checkpoint changed: {item['checkpoint']}")
    if any(f["kind"] == "rates_pretrained" and not {f["pretraining_checkpoint_sha256"],
                                                     f["inner_pretraining_checkpoint_sha256"]} <= encoders
           for f in result["fits"]):
        raise ValueError("A pretrained fine-tune does not link to a recorded pretraining checkpoint")
    analysis = report(config, dev, {a: c["folds"] for a, c in ctxs.items()}, r3, variants, groups,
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
    lines = ["# Prior-season workload-share ablation", "",
             "S on the frozen R3 held-out cohort (lower is better). 2025 was not evaluated.", "",
             "| Variant | baseline | share | share - baseline | Athlete 95% | Destination 95% |",
             "| --- | ---: | ---: | ---: | --- | --- |"]
    for v, item in sorted(analysis["scores"].items(), key=lambda kv: kv[1]["baseline"]["selection_score"]):
        c = analysis["comparisons"][f"{v}:share_minus_baseline"]
        a, d = (c["intervals"][g]["interval_95_percentile"] for g in ("athlete", "destination"))
        lines.append(f"| {v} | {item['baseline']['selection_score']:.4f} | {item['share']['selection_score']:.4f} | "
                     f"{c['difference']:+.4f} | [{a[0]:+.4f}, {a[1]:+.4f}] | [{d[0]:+.4f}, {d[1]:+.4f}] |")
    lines += ["", f"Decisions: {json.dumps(analysis['decisions'])}", f"Champion: {json.dumps(analysis['champion'])}"]
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "verify"))
    parser.add_argument("--config", type=Path, default=Path("config/regular_season_rates_usage.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/regular_season_rates/usage"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        (run if args.mode == "run" else run_verify)(args)


if __name__ == "__main__":
    main()
