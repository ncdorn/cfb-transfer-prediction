"""Audit zero-production coverage and decompose pretraining differences without changing labels."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from phase2_models import POSITIONS, digest, load_dataset, metrics, targets
from run_phase2 import paired_interval, score_errors, write_json
from summarize_phase3 import prediction_groups


def zero_pair(row):
    return all(row["target_mask"]) and row["targets"] == [0, 0]


def coverage(rows):
    return {"rows": len(rows), "zero_pairs": sum(zero_pair(r) for r in rows),
            "by_position": {p: {"rows": sum(r["position"] == p for r in rows),
                                "zero_pairs": sum(r["position"] == p and zero_pair(r) for r in rows)}
                            for p in POSITIONS}}


def balanced_mean(folds, values):
    components = []
    for year, fold in folds.items():
        for position in POSITIONS:
            selected = np.array([r["position"] == position for r in fold["rows"]])
            if not selected.any():
                raise ValueError("Missing position in frozen evaluation rows")
            components.append(float(values[year][selected].mean()))
    return float(np.mean(components))


def decompose(folds, reference, model, repetitions):
    result = {"overall": paired_interval(folds, reference, model, repetitions), "groups": {}}
    for name in ("verified_zero_pair", "other_labeled_pair"):
        masks = {year: np.array([zero_pair(r) == (name == "verified_zero_pair") for r in f["rows"]])
                 for year, f in folds.items()}
        # Keep every evaluation row in denominators, so group contributions sum to the primary score.
        reference_part = {year: reference[year] * masks[year] for year in folds}
        model_part = {year: model[year] * masks[year] for year in folds}
        result["groups"][name] = {
            "reference_score_contribution": balanced_mean(folds, reference_part),
            "model_score_contribution": balanced_mean(folds, model_part),
            "model_minus_reference_contribution": paired_interval(folds, reference_part, model_part, repetitions),
            "rows_by_year": {str(year): int(mask.sum()) for year, mask in masks.items()}}
    total = sum(group["model_minus_reference_contribution"]["difference"] for group in result["groups"].values())
    if not math.isclose(total, result["overall"]["difference"], rel_tol=0, abs_tol=1e-12):
        raise ValueError("Label-group contributions do not reproduce the primary score difference")
    return result


def selected_errors(run, groups, variant, manifest, indexed):
    index = run["selected"][variant]["configuration_index"]
    errors, summaries = {}, {}
    for year in (2023, 2024):
        fold = manifest["folds"][str(year)]
        rows = [indexed[key] for key in fold["partitions"]["heldout"]]
        values, _ = targets(rows)
        scales = fold["evaluation_yards_scales_ddof0"]
        seed_errors, per_seed = [], []
        for seed in run["config"]["seeds"]:
            records = groups[(variant, index, year, seed)]
            if [r["example_id"] for r in records] != fold["partitions"]["heldout"]:
                raise ValueError("Predictions differ from frozen evaluation rows/order")
            predictions = np.array([r["prediction"] for r in records])
            fit = next(f for f in run["fits"] if all(f.get(k) == v for k, v in
                       (("variant", variant), ("configuration_index", index), ("year", year), ("seed", seed))))
            if metrics(rows, predictions, scales) != fit["metrics"]:
                raise ValueError("Saved predictions do not reproduce metrics")
            seed_errors.append(score_errors(rows, predictions, scales))
            summary = {}
            for name in ("verified_zero_pair", "other_labeled_pair"):
                summary[name] = {}
                for position in POSITIONS:
                    selected = np.array([r["position"] == position and zero_pair(r) == (name == "verified_zero_pair") for r in rows])
                    if not selected.any():
                        summary[name][position] = {"rows": 0}
                        continue
                    residual = predictions[selected] - values[selected]
                    summary[name][position] = {"rows": int(selected.sum()),
                        "count_mae": float(np.abs(residual[:, 0]).mean()),
                        "yards_mae": float(np.abs(residual[:, 1]).mean()),
                        "yards_mean_signed_error": float(residual[:, 1].mean())}
            per_seed.append({"seed": seed, "groups": summary})
        errors[year] = np.mean(seed_errors, axis=0)
        summaries[str(year)] = per_seed
    return errors, summaries


def analyze(args):
    started = time.perf_counter()
    manifest, indexed = load_dataset(args.dataset_dir)
    prior = json.loads(args.prior_run.read_text())
    flat_hash = manifest["outputs"]["flat.jsonl"]["sha256"]
    if prior["flat_sha256"] != flat_hash or prior["test_2025_evaluated"]:
        raise ValueError("Prior run must use the frozen dataset without 2025 evaluation")
    consumed = prior["cumulative_development_hours"]
    budget = manifest["config"]["compute_budget"]
    if not math.isfinite(consumed) or not 0 <= consumed < budget["development_device_hours"]:
        raise RuntimeError("No development compute budget remains")
    if args.output_dir.exists():
        raise FileExistsError(f"Use a new output directory: {args.output_dir}")
    directories = {"scratch_mlp": args.baseline_dir, "scratch_gru": args.sequence_dir,
                   "original": args.pretraining_dir, "slow": args.finetuning_dir, "decay": args.regularization_dir}
    runs, groups = {}, {}
    for name, directory in directories.items():
        runs[name] = json.loads((directory / "run.json").read_text())
        if (runs[name]["flat_sha256"] != flat_hash or runs[name]["test_2025_evaluated"] or
                runs[name]["config"]["seeds"] != manifest["config"]["seeds"]):
            raise ValueError("All label-diagnostic sources must share data, seeds, and the 2025 guard")
        groups[name] = prediction_groups(directory, runs[name])
    if consumed < runs["decay"]["cumulative_development_hours"]:
        raise ValueError("Prior compute must include both sequential optimizer experiments")
    training_coverage, folds = {}, {}
    for year in (2023, 2024):
        fold = manifest["folds"][str(year)]
        training_coverage[str(year)] = {name: coverage([indexed[key] for key in fold["partitions"][name]])
                                       for name in ("pretraining", "transfer_train", "heldout")}
        folds[year] = {"rows": [indexed[key] for key in fold["partitions"]["heldout"]]}
    comparisons, summaries = {}, {}
    for stage in ("original", "slow", "decay"):
        for family in ("mlp", "gru"):
            for context in ("player", "destination"):
                scratch_source = f"scratch_{family}" if stage == "original" else stage
                scratch = f"{family}_h3_{context}" if stage == "original" else f"{family}_scratch_{stage}_h3_{context}"
                pretrained = f"{family}_pretrained_h3_{context}" if stage == "original" else f"{family}_pretrained_{stage}_h3_{context}"
                reference, reference_summaries = selected_errors(runs[scratch_source], groups[scratch_source], scratch, manifest, indexed)
                model, model_summaries = selected_errors(runs[stage], groups[stage], pretrained, manifest, indexed)
                key = f"{stage}_{family}_{context}"
                comparisons[key] = decompose(folds, reference, model, args.bootstrap_repetitions)
                summaries[key] = {"scratch": reference_summaries, "pretrained": model_summaries}
    elapsed = time.perf_counter() - started
    cumulative = consumed + elapsed / 3600
    if cumulative > budget["development_device_hours"]:
        raise RuntimeError("Development compute budget exhausted")
    report = {"dataset_manifest_sha256": digest(args.dataset_dir / "manifest.json"), "flat_sha256": flat_hash,
              "script_sha256": digest(__file__), "prior_run_sha256": digest(args.prior_run),
              "source_run_sha256": {name: digest(directory / "run.json") for name, directory in directories.items()},
              "test_2025_evaluated": False, "training_coverage": training_coverage,
              "comparisons": comparisons, "position_target_errors": summaries,
              "elapsed_seconds": elapsed, "prior_development_hours": consumed,
              "cumulative_development_hours": cumulative, "cumulative_pilot_hours": prior["cumulative_pilot_hours"],
              "budget_revision": prior["budget_revision"], "pretraining_run_sha256": digest(args.pretraining_dir / "run.json"),
              "interpretation": "Zero means both targets are verified and exactly zero. Missing pairs are not zeros. "
                                "Group contributions retain full-fold position/year denominators and sum to the primary difference. "
                                "This descriptive association does not identify the cause of pretraining effects. "
                                "Intervals condition on selected models and omit repeated-tuning uncertainty."}
    args.output_dir.mkdir(parents=True)
    write_json(args.output_dir / "analysis.json", report)
    lines = ["# Phase 4 zero-production label diagnostic", "", report["interpretation"], "",
             "| Comparison: pretrained minus scratch | Overall | Verified-zero contribution | Other-label contribution |",
             "| --- | ---: | ---: | ---: |"]
    for name, value in comparisons.items():
        zero = value["groups"]["verified_zero_pair"]["model_minus_reference_contribution"]["difference"]
        other = value["groups"]["other_labeled_pair"]["model_minus_reference_contribution"]["difference"]
        lines.append(f"| {name} | {value['overall']['difference']:+.4f} | {zero:+.4f} | {other:+.4f} |")
    lines += ["", "Contributions sum before rounding. Positive values favor scratch. Counts and yards remain separate in analysis.json.", "",
              "No labels, eligibility rules, model choices, or source artifacts were changed. 2025 was not evaluated."]
    (args.output_dir / "summary.md").write_text("\n".join(lines) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/processed/phase1"))
    parser.add_argument("--baseline-dir", type=Path, default=Path("outputs/phase2/development"))
    parser.add_argument("--sequence-dir", type=Path, default=Path("outputs/phase3/development"))
    parser.add_argument("--pretraining-dir", type=Path, default=Path("outputs/phase4/development"))
    parser.add_argument("--finetuning-dir", type=Path, default=Path("outputs/phase4/finetuning_diagnostic"))
    parser.add_argument("--regularization-dir", type=Path, default=Path("outputs/phase4/regularization_diagnostic"))
    parser.add_argument("--prior-run", type=Path, default=Path("outputs/phase4/regularization_diagnostic/run.json"))
    parser.add_argument("--bootstrap-repetitions", type=int, default=1000)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.bootstrap_repetitions < 1:
        raise ValueError("Bootstrap repetitions must be positive")
    report = analyze(args)
    print(f"Verified predictions for 12 label-group comparisons; cumulative CPU hours {report['cumulative_development_hours']:.4f}")


if __name__ == "__main__":
    main()
