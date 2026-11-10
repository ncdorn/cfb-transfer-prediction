"""Verify Phase 4 checkpoint/corpus lineage and report pretraining gains by target."""

import argparse
import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

from phase2_models import digest, load_dataset, metrics, predict_network
from run_phase2 import prepare, variant_name, write_json
from run_phase3 import restore_checkpoint
from run_phase4 import corpus_summary, pretraining_data, reference_errors
from summarize_phase3 import prediction_groups


def summarize(run_dir, baseline_dir, sequence_dir, dataset_dir, write_report=True):
    run = json.loads((run_dir / "run.json").read_text())
    manifest, rows = load_dataset(dataset_dir)
    references = {family: json.loads((directory / "run.json").read_text())
                  for family, directory in (("mlp", baseline_dir), ("gru", sequence_dir))}
    if (run["test_2025_evaluated"] or run["flat_sha256"] != manifest["outputs"]["flat.jsonl"]["sha256"] or
            run["dataset_manifest_sha256"] != digest(dataset_dir / "manifest.json") or
            run["baseline_run_sha256"] != digest(baseline_dir / "run.json") or
            run["sequence_run_sha256"] != digest(sequence_dir / "run.json")):
        raise ValueError("Phase 4 must preserve its frozen dataset and scratch references without 2025 evaluation")
    reference_errors(Namespace(baseline_dir=baseline_dir, sequence_dir=sequence_dir), manifest, rows, references)
    groups = prediction_groups(run_dir, run)
    sources = {}
    expected_sources = {(family, index, year, seed, internal)
                        for family in ("mlp", "gru") for index in range(len(run["config"][family]))
                        for year in (2023, 2024) for seed in run["config"]["seeds"] for internal in (False, True)}
    for source in run["pretraining"]:
        key = tuple(source[k] for k in ("encoder", "configuration_index", "year", "seed", "internal"))
        if key not in expected_sources or key in sources:
            raise ValueError("Unexpected or duplicate pretraining checkpoint")
        fold = manifest["folds"][str(source["year"])]
        training, validation, refit, selector_pre, scales = pretraining_data(
            rows, fold, source["year"], source["internal"])
        _, heldout, preprocessing, _ = prepare(rows, fold, source["year"], 3, False, True, source["internal"])
        if (source["boundary_exclusive"] != source["year"] - int(source["internal"]) or
                source["selector_preprocessing"] != selector_pre.metadata() or
                source["preprocessing"] != preprocessing.metadata() or source["selector_yards_scales_ddof0"] != scales or
                source["duration"] != source["selector_training"]["best_epoch"]):
            raise ValueError("Pretraining temporal/preprocessing lineage mismatch")
        for name, part in (("duration_train", training), ("duration_validation", validation), ("corpus", refit)):
            if source[name] != corpus_summary(part, heldout):
                raise ValueError("Pretraining corpus manifest mismatch")
        if digest(source["manifest"]) != source["manifest_sha256"]:
            raise ValueError("Pretraining manifest hash mismatch")
        saved_manifest = json.loads(Path(source["manifest"]).read_text())
        if saved_manifest != {k: v for k, v in source.items() if k not in ("manifest", "manifest_sha256")}:
            raise ValueError("Pretraining manifest differs from run report")
        restore_checkpoint(source)
        saved = torch.load(source["checkpoint"], weights_only=True)
        if (saved["preprocessing"] != source["preprocessing"] or saved["settings"] != source["settings"] or
                saved["duration"] != source["duration"] or
                saved["boundary_exclusive"] != source["boundary_exclusive"] or
                saved["corpus_ids_sha256"] != source["corpus"]["example_ids_sha256"]):
            raise ValueError("Pretraining checkpoint metadata mismatch")
        sources[key] = source
    if set(sources) != expected_sources:
        raise ValueError("Missing pretraining checkpoints")
    seen = set()
    for fit in run["fits"]:
        key = tuple(fit[k] for k in ("variant", "configuration_index", "year", "seed"))
        if key in seen:
            raise ValueError("Duplicate fine-tuning fit")
        seen.add(key)
        family, index, year, seed = (fit[k] for k in ("encoder", "configuration_index", "year", "seed"))
        context = fit["variant"].endswith("destination")
        fold = manifest["folds"][str(year)]
        _, heldout, pre, scales = prepare(rows, fold, year, 3, context, True)
        _, _, inner_pre, _ = prepare(rows, fold, year, 3, context, True, True)
        for internal, name in ((True, "inner_pretraining_checkpoint_sha256"), (False, "pretraining_checkpoint_sha256")):
            if fit[name] != sources[(family, index, year, seed, internal)]["checkpoint_sha256"]:
                raise ValueError("Fine-tuning initialized from the wrong temporal checkpoint")
        saved = torch.load(fit["checkpoint"], weights_only=True)
        if (fit["preprocessing"] != pre.metadata() or fit["inner_preprocessing"] != inner_pre.metadata() or
                saved["preprocessing"] != fit["preprocessing"] or saved["settings"] != fit["settings"] or
                saved["pretraining_checkpoint_sha256"] != fit["pretraining_checkpoint_sha256"] or
                saved["duration"] != fit["duration"] or fit["duration"] != fit["inner_training"]["best_epoch"]):
            raise ValueError("Fine-tuning preprocessing or duration mismatch")
        records = groups[key]
        if [r["example_id"] for r in records] != fold["partitions"]["heldout"]:
            raise ValueError("Fine-tuning predictions differ from frozen evaluation rows/order")
        predictions = np.array([r["prediction"] for r in records])
        if (metrics(heldout, predictions, scales) != fit["metrics"] or
                not np.array_equal(predict_network(restore_checkpoint(fit), pre, heldout), predictions)):
            raise ValueError("Fine-tuning checkpoint does not reproduce predictions/metrics exactly")
    expected_fits = {(variant_name(family + "_pretrained", 3, context), index, year, seed)
                     for family in ("mlp", "gru") for context in run["config"]["destination_context"]
                     for index in range(len(run["config"][family])) for year in (2023, 2024)
                     for seed in run["config"]["seeds"]}
    if seen != expected_fits or set(groups) != expected_fits:
        raise ValueError("Incomplete or unexpected fine-tuning fits/predictions")
    differences = {}
    for family, reference in references.items():
        for context in run["config"]["destination_context"]:
            scratch = variant_name(family, 3, context)
            pretrained = variant_name(family + "_pretrained", 3, context)
            by_year = {}
            for year in (2023, 2024):
                fits = {name: [f for f in source["fits"] if f["variant"] == name and f["year"] == year and
                              f["configuration_index"] == source["selected"][name]["configuration_index"]]
                        for name, source in ((scratch, reference), (pretrained, run))}
                by_year[str(year)] = {position: {target: {
                    measure + "_difference": float(np.mean([f["metrics"]["by_position"][position][target][measure]
                                                            for f in fits[pretrained]]) -
                                                   np.mean([f["metrics"]["by_position"][position][target][measure]
                                                            for f in fits[scratch]]))
                    for measure in ("mae", "rmse")} for target in ("count", "yards")}
                    for position in ("QB", "RB", "WR", "TE")}
            differences[pretrained + "_minus_" + scratch] = by_year
    compute = {"pretraining": {"optimizer_steps": sum(s[stage]["optimizer_steps"] for s in sources.values()
                                                     for stage in ("selector_training", "refit_training")),
                               "seconds": sum(s[stage]["seconds"] for s in sources.values()
                                              for stage in ("selector_training", "refit_training"))},
               "fine_tuning": {"optimizer_steps": sum(f[stage]["optimizer_steps"] for f in run["fits"]
                                                     for stage in ("inner_training", "outer_training")),
                               "seconds": sum(f[stage]["seconds"] for f in run["fits"]
                                              for stage in ("inner_training", "outer_training"))}}
    report = {"run_sha256": digest(run_dir / "run.json"), "script_sha256": digest(__file__),
              "verified_pretraining_checkpoints": len(sources), "verified_transfer_checkpoints": len(seen),
              "test_2025_evaluated": False, "compute": compute,
              "target_error_differences": differences,
              "interpretation": "Selected pretrained minus scratch errors, averaged across seeds within each position/year. "
                                "Counts and yards retain their own units. Negative values favor pretraining."}
    if write_report:
        write_json(run_dir / "verification.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("outputs/phase4/development"))
    parser.add_argument("--baseline-dir", type=Path, default=Path("outputs/phase2/development"))
    parser.add_argument("--sequence-dir", type=Path, default=Path("outputs/phase3/development"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/processed/phase1"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = summarize(args.run_dir, args.baseline_dir, args.sequence_dir, args.dataset_dir)
    print(json.dumps({key: report[key] for key in ("verified_pretraining_checkpoints", "verified_transfer_checkpoints", "compute")}, indent=2))


if __name__ == "__main__":
    main()
