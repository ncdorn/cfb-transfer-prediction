"""Compare the selected R3 rate GRUs on shuffled, athlete-grouped transfer splits.

Reuses the R3 training path (`run_rates.pretrain`, `run_rates.neural_fit`) on custom partitions keyed by split
seed. Development athletes are removed from every training, normalization and pretraining row; inner-validation
athletes are also removed from the inner partitions. Seasons are mixed, so this is a retrospective
unseen-athlete diagnostic, not a forecast. 2025 is never touched.
"""

import argparse
import json
import math
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from diagnose_gru_random_split import split_athletes
from diagnose_mlp_random_split import athlete_overlap, partition_metadata
from phase2_models import POSITIONS, digest
from rate_models import RatePreprocessor, TargetTransform, evaluation_scales, load_dataset, persistence, train
from run_rates import (KIND_SUFFIX, RATES, VARIANTS, neural_fit, pretrain, save_predictions, scale_array, score,
                       steps, variant_name, write_json)

SCRIPTS = [Path(__file__)] + [Path(__file__).with_name(name) for name in (
    "run_rates.py", "rate_models.py", "phase2_models.py", "diagnose_gru_random_split.py", "diagnose_mlp_random_split.py")]
PRETRAINING = ("pretraining", "pretraining_duration_train", "pretraining_duration_validation")


class SplitStream:
    """R3's prediction writer labels rows by fold year; here that key is the split seed."""

    def __init__(self, stream, rows):
        self.stream, self.rows = stream, rows

    def write(self, line):
        record = json.loads(line)
        record["split_seed"] = record.pop("year")
        record["outcome_year"] = self.rows[record["example_id"]]["outcome_year"]
        self.stream.write(json.dumps(record, allow_nan=False) + "\n")

    def flush(self):
        self.stream.flush()


def without(rows, athletes):
    return [r for r in rows if r["player_id"] not in athletes]


def split_partitions(pool, fold, rows, config, seed, minimum):
    """Athlete-grouped transfer splits plus same-school corpora purged of held-out athletes."""
    training, development = split_athletes(pool, config["development_fraction"], seed, config["group_by"])
    inner_training, inner_validation = split_athletes(training, config["internal_validation_fraction"], seed + 10000,
                                                      config["group_by"])
    held = {r["player_id"] for r in development}
    inner_held = held | {r["player_id"] for r in inner_validation}
    part = {"transfer_train": training, "heldout": development,
            "internal_transfer_train": inner_training, "internal_transfer_validation": inner_validation}
    purge = {}
    for name in PRETRAINING:
        source = [rows[key] for key in fold["partitions"][name]]
        if any(r["cohort"] != "same_school" for r in source):
            raise ValueError(f"{name} must contain only same-school rows")
        part[name], part["internal_" + name] = without(source, held), without(source, inner_held)
        purge[name] = {"source_rows": len(source), "outer_rows": len(part[name]),
                       "internal_rows": len(part["internal_" + name])}
    for prefix in ("", "internal_"):
        ids = [{r["example_id"] for r in part[prefix + name]} for name in PRETRAINING]
        if ids[1] & ids[2] or ids[1] | ids[2] != ids[0]:
            raise ValueError("Purged duration partitions must disjointly cover the purged corpus")
    for name, members in part.items():
        excluded = inner_held if name.startswith("internal_") and name != "internal_transfer_validation" else held
        if name not in ("heldout", "internal_transfer_validation") and {r["player_id"] for r in members} & excluded:
            raise ValueError(f"Held-out athlete remains in {name}")
    frozen = {variant: scale_array(fold["evaluation_rate_scales_ddof0"][variant]) for variant in VARIANTS}
    scales = {variant: {"outer": frozen[variant]} for variant in VARIANTS}
    scales["all_accepted"]["inner"] = evaluation_scales(inner_training, minimum)
    return {"part": part, "scales": scales}, purge


def common_score(by_position, scales):
    return float(np.mean([by_position[p][t]["mae"] / scales[p][t] for p in POSITIONS for t in RATES]))


def temporal_reference(r3, treatments, scales):
    """Frozen R3 selections rescored on the shared 2024 scales from saved seed-mean MAEs; no refits."""
    result = {}
    for name, index in [(t["variant"], t["configuration_index"]) for t in treatments] + [("persistence", 0)]:
        chosen = r3["selected"].get(name)
        if chosen is None or chosen["configuration_index"] != index:
            raise ValueError(f"Treatment must match the selected R3 configuration: {name}")
        by_year = {year: common_score(value["by_position"], scales) for year, value in chosen["by_year"].items()}
        result[name] = {"original": chosen["selection_score"], "common_scales_by_year": by_year,
                        "common_scales": float(np.mean(list(by_year.values())))}
    return result


def summarize(fits, split_seeds):
    result = {}
    for variant in sorted({f["variant"] for f in fits}):
        selected = [f for f in fits if f["variant"] == variant]
        by_split = {str(s): float(np.mean([f["metrics"]["primary_rate_score"] for f in selected if f["split_seed"] == s]))
                    for s in split_seeds}
        result[variant] = {
            "by_split": by_split, "mean": float(np.mean(list(by_split.values()))),
            "development_split_std_ddof0": float(np.std(list(by_split.values()))),
            "sensitivity_mean": float(np.mean([f["metrics"]["sensitivity"][VARIANTS[1]]["primary_rate_score"]
                                               for f in selected])),
            "games_mae": float(np.mean([f["metrics"]["games_played"]["mae"] for f in selected])),
            "by_position": {p: {t: float(np.mean([f["metrics"]["by_position"][p][t]["mae"] for f in selected]))
                                for t in RATES} for p in POSITIONS}}
        if variant != "persistence":
            result[variant]["mean_within_split_seed_std_ddof0"] = float(np.mean([np.std([
                f["metrics"]["primary_rate_score"] for f in selected if f["split_seed"] == s]) for s in split_seeds]))
            result[variant]["durations"] = sorted(f["duration"] for f in selected)
    return result


def validate(config, r3_config, manifest):
    if config["dataset_version"] != manifest["dataset_version"] or config["history_length"] != 3:
        raise ValueError("Use the frozen rate dataset and three-season GRU histories")
    if config["seeds"] != r3_config["seeds"] or config["group_by"] != "player_id":
        raise ValueError("Retain the R3 model seeds and athlete grouping")
    if config["pool_fold"] != 2024 or config["reference_fold"] != 2024:
        raise ValueError("Pool and scales come from the 2024 development fold")
    if not config["split_seeds"] or len(set(config["split_seeds"])) != len(config["split_seeds"]):
        raise ValueError("Provide unique split seeds")
    names = [t["variant"] for t in config["treatments"]]
    if not names or len(set(names)) != len(names):
        raise ValueError("Provide unique treatments")
    for t in config["treatments"]:
        if (t["kind"] not in ("rates_scratch", "rates_pretrained") or
                t["variant"] != variant_name("gru" + KIND_SUFFIX[t["kind"]], 3, t["destination_context"]) or
                not 0 <= t["configuration_index"] < len(r3_config["neural"]["gru"])):
            raise ValueError(f"Invalid GRU treatment: {t['variant']}")


def fit_all(ctx, config, result, log):
    gru = ctx["config"]["neural"]["gru"]
    pretrained = sorted({t["configuration_index"] for t in config["treatments"] if t["kind"] == "rates_pretrained"})
    for split_seed in config["split_seeds"]:
        part = ctx["folds"][split_seed]["part"]
        rates, games, medians = persistence(part["transfer_train"], part["heldout"])
        save_predictions(ctx["stream"], "persistence", 0, 0, split_seed, part["heldout"], rates, games)
        log({"variant": "persistence", "kind": "persistence", "configuration_index": 0, "settings": None,
             "split_seed": split_seed, "seed": 0, "duration": None, "missing_history_medians": medians,
             "metrics": score(part["heldout"], rates, games, ctx["folds"][split_seed]["scales"])})
        for seed in config["seeds"]:
            sources = {}
            for index in pretrained:
                sources[index] = {}
                for stage in ("inner", "outer"):
                    state, report = pretrain(ctx, "gru", index, gru[index], split_seed, stage == "inner", seed)
                    report["split_seed"] = report.pop("year")
                    report["boundary_exclusive"] = None  # mixed-season corpus, purged by athlete instead
                    result["pretraining"].append(report)
                    sources[index][stage] = (state, report)
            for t in config["treatments"]:
                index = t["configuration_index"]
                fit = neural_fit(ctx, t["kind"], "gru", 3, t["destination_context"], index, gru[index], split_seed, seed,
                                 sources[index] if t["kind"] == "rates_pretrained" else None)
                fit["split_seed"] = fit.pop("year")
                log(fit)
        ctx["checkpoint_run"]()


def run(args):
    config = json.loads(args.config.read_text())
    r3 = json.loads(args.reference_run.read_text())
    r3_config = r3["config"]
    budget = json.loads(Path(r3_config["budget_contract"]).read_text())["compute_budget"]
    manifest, rows = load_dataset(args.dataset_dir, config["dataset_version"])
    if (r3["status"] != "complete" or r3["test_2025_evaluated"] or
            r3["flat_sha256"] != manifest["outputs"]["flat.jsonl"]["sha256"]):
        raise ValueError("Reference R3 run must be complete, on the same dataset, without 2025 evaluation")
    validate(config, r3_config, manifest)
    if not 1 <= config["pilot_epochs"] <= budget["max_pretraining_epochs"]:
        raise ValueError("Invalid pilot epochs")
    fold = manifest["folds"][str(config["pool_fold"])]
    frozen_scales = fold["evaluation_rate_scales_ddof0"]["all_accepted"]
    reference = temporal_reference(r3, config["treatments"], frozen_scales)
    prior = json.loads(args.prior_run.read_text())
    consumed = prior["cumulative_development_hours"]
    if not math.isfinite(consumed) or consumed < r3["cumulative_development_hours"]:
        raise ValueError("Prior run must account for at least the R3 run's compute")
    remaining = budget["development_device_hours"] - consumed
    if remaining <= 0:
        raise RuntimeError("No development compute budget remains")
    if args.output_dir.exists():
        raise FileExistsError(f"Use a new output directory: {args.output_dir}")
    torch.set_num_threads(r3_config["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    pool = [rows[key] for key in sorted(set(fold["partitions"]["transfer_train"]) | set(fold["partitions"]["heldout"]))]
    earlier = manifest["folds"]["2023"]["partitions"]
    if (any(r["cohort"] != "transfer" or r["outcome_year"] >= 2025 for r in pool) or
            not set(earlier["transfer_train"]) | set(earlier["heldout"]) <= {r["example_id"] for r in pool}):
        raise ValueError("Pool must be the pre-2025 transfer pairs of both development folds")
    minimum = manifest["config"]["scale_min_training_rate_pairs"]
    folds, purges = {}, {}
    for seed in config["split_seeds"]:
        folds[seed], purges[seed] = split_partitions(pool, fold, rows, config, seed, minimum)
    ctx = {"config": r3_config, "budget": budget, "minimum": minimum, "transforms": {}, "folds": folds,
           "deadline": started + remaining * 3600,
           "checkpoints": args.output_dir / "checkpoints", "pretraining_dir": args.output_dir / "pretraining"}
    # Pilot: short GRU pretraining on the largest purged corpus; 2x margin on the full step ceiling.
    widest = max((r3_config["neural"]["gru"][t["configuration_index"]] for t in config["treatments"]),
                 key=lambda s: s["hidden_size"])
    corpus = folds[config["split_seeds"][0]]["part"]["pretraining"]
    _, pilot = train(widest, RatePreprocessor().fit(corpus, [], 3, False),
                     TargetTransform().fit(corpus, "rates", r3_config["games_max"]), corpus, 0, config["pilot_epochs"],
                     budget, r3_config["loss"]["target_weights"], "gru", deadline=ctx["deadline"],
                     delta=r3_config["loss"]["delta"])
    pretrained = {t["configuration_index"] for t in config["treatments"] if t["kind"] == "rates_pretrained"}
    ceiling = 0
    for value in folds.values():
        part, batch = value["part"], budget["batch_size"]
        ceiling += len(config["treatments"]) * sum(steps(part[name], budget["max_transfer_epochs"], batch)
                                                   for name in ("internal_transfer_train", "transfer_train"))
        ceiling += len(pretrained) * sum(steps(part[prefix + name], budget["max_pretraining_epochs"], batch)
                                         for prefix in ("", "internal_") for name in PRETRAINING[:2])
    ceiling *= len(config["seeds"])
    estimated = 2 * pilot["seconds"] / pilot["optimizer_steps"] * ceiling / 3600
    if estimated > remaining:
        raise RuntimeError("Pilot estimate exceeds the remaining development budget")
    ctx["checkpoints"].mkdir(parents=True)
    ctx["pretraining_dir"].mkdir()
    result = {"created_at": datetime.now(timezone.utc).isoformat(), "dataset_version": manifest["dataset_version"],
              "dataset_manifest_sha256": digest(args.dataset_dir / "manifest.json"),
              "flat_sha256": manifest["outputs"]["flat.jsonl"]["sha256"], "config": config,
              "config_sha256": digest(args.config), "scripts": {str(p): digest(p) for p in SCRIPTS},
              "reference_run_sha256": digest(args.reference_run), "prior_run_sha256": digest(args.prior_run),
              "versions": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__},
              "status": "running", "test_2025_evaluated": False, "prior_development_hours": consumed,
              "pilot": pilot, "optimizer_step_ceiling": ceiling, "estimated_hours_with_2x_margin": estimated,
              "evaluation_rate_scales_ddof0": frozen_scales,
              "protocol": "Position-stratified 80/20 splits of the 2024 fold's pre-2025 transfer pool, grouped by "
                          "athlete; nested 90/10 athlete-grouped duration selection with inner-training rate scales. "
                          "Held-out athletes are removed from transfer training and from the 2024 fold's same-school "
                          "pretraining/normalization corpora (inner-validation athletes also from inner corpora). "
                          "Seasons are mixed, and destination prior-season team totals can aggregate held-out "
                          "athletes' outcomes. R3 training code, loss, epochs and selected configurations; no search. "
                          "Reported scores use the 2024 fold's frozen transfer-training rate scales.",
              "temporal_reference": reference, "partitions": {}, "fits": [], "pretraining": []}
    for seed, value in folds.items():
        part = value["part"]
        result["partitions"][str(seed)] = {
            **{name: partition_metadata(part[name]) for name in (
                "transfer_train", "heldout", "internal_transfer_train", "internal_transfer_validation")},
            "athlete_overlap": athlete_overlap(part["transfer_train"], part["heldout"]),
            "inner_athlete_overlap": athlete_overlap(part["internal_transfer_train"], part["internal_transfer_validation"]),
            "same_school_purge": purges[seed],
            "inner_rate_scales_ddof0": value["scales"]["all_accepted"]["inner"].tolist()}

    def checkpoint_run():
        result["elapsed_seconds"] = time.perf_counter() - started
        result["development_device_hours"] = result["elapsed_seconds"] / 3600
        result["cumulative_development_hours"] = consumed + result["development_device_hours"]
        write_json(args.output_dir / "run.json", result)
        if result["cumulative_development_hours"] > budget["development_device_hours"]:
            raise RuntimeError("Development compute budget exhausted")

    def log(fit):
        result["fits"].append(fit)
        print(f"{fit['variant']} split {fit['split_seed']} s{fit['seed']}: "
              f"S={fit['metrics']['primary_rate_score']:.4f} duration={fit['duration']}", flush=True)

    ctx["checkpoint_run"] = checkpoint_run
    checkpoint_run()
    try:
        with (args.output_dir / "predictions.jsonl").open("w") as stream:
            ctx["stream"] = SplitStream(stream, rows)
            fit_all(ctx, config, result, log)
    except BaseException:
        result["status"] = "failed"  # record spent compute for the cumulative chain
        checkpoint_run()
        raise
    result["summary"] = summarize(result["fits"], config["split_seeds"])
    result["predictions_sha256"] = digest(args.output_dir / "predictions.jsonl")
    result["status"] = "complete"
    checkpoint_run()
    print(json.dumps({"summary": {k: {m: v[m] for m in ("mean", "development_split_std_ddof0")}
                                  for k, v in result["summary"].items()}, "temporal_reference": reference}, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/rate_gru_random_split_80_20_diagnostic.json"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/processed/regular_season_rates/rates-v1"))
    parser.add_argument("--reference-run", type=Path, default=Path("outputs/regular_season_rates/development/run.json"))
    parser.add_argument("--prior-run", type=Path, required=True, help="Latest run.json accounting for cumulative compute")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/regular_season_rates/random_split_80_20_diagnostic"))
    with threadpool_limits(limits=1):
        run(parser.parse_args())


if __name__ == "__main__":
    main()
