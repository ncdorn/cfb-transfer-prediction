"""Verify frozen artifacts and reproduce saved predictions/results without modifying them."""

import argparse
import json
from pathlib import Path

import run_rates_final_v2 as final
from package_reproduction_artifacts import AUDIT, CONFIG, FINAL, MANIFEST, REHEARSAL, relative_path
from threadpoolctl import threadpool_limits


def require_equal(actual, expected, message):
    if actual != expected:
        raise ValueError(message)


def verify_artifacts(manifest):
    require_equal(final.digest(CONFIG), manifest["config_sha256"], "Bundle uses a different frozen contract")
    if not manifest["files"]:
        raise ValueError("Artifact manifest is empty")
    for name, expected in manifest["files"].items():
        path = relative_path(name)
        if path.as_posix() != name or path.parts[0] not in ("data", "outputs"):
            raise ValueError(f"Invalid bundled artifact: {name}")
        require_equal(final.digest(path), expected, f"Artifact hash mismatch: {name}")


def reproduce(manifest):
    verify_artifacts(manifest)
    config, dataset, rows = final.load_inputs(CONFIG)
    results = {}
    for year, directory in ((2024, REHEARSAL), (2025, FINAL)):
        before = {p.name: final.digest(p) for p in directory.iterdir() if p.is_file()}
        run = final.read_json(directory / "run.json")
        require_equal(run["status"], "complete", "Incomplete saved run")
        require_equal(run["year"], year, "Saved run has wrong evaluation year")
        require_equal(run["phase"], "rehearse" if year == 2024 else "refit", "Wrong saved run phase")
        require_equal(run["config_sha256"], final.digest(CONFIG), "Run uses a different contract")
        transfer, corpus = final.training_parts(dataset, rows, year)
        heldout = (final.models.partition(rows, dataset["folds"]["2024"], "heldout", 2025)
                   if year == 2024 else final.reserved_inputs(config, dataset))
        final.verify_training_metadata(config, run, transfer, corpus, heldout)
        predictions = final.bundle_predictions(config, run, transfer, heldout)
        require_equal(final.digest(directory / "predictions.jsonl"), run["predictions_sha256"], "Saved prediction hash mismatch")
        require_equal(predictions, final.read_rows_predictions(directory / "predictions.jsonl"), "Checkpoint predictions differ")
        if year == 2025:
            seal = final.read_json(directory / "prediction_seal.json")
            for key, path in (("config_sha256", CONFIG), ("run_sha256", directory / "run.json"),
                              ("predictions_sha256", directory / "predictions.jsonl")):
                require_equal(seal[key], final.digest(path), "Prediction seal mismatch")
            audit = final.read_json(AUDIT)
            require_equal(audit["protocol_sha256"], final.digest(CONFIG), "Outcome protocol mismatch")
            require_equal(audit["acceptance_sha256"], final.digest("config/participation_acceptance.json"), "Acceptance rules changed")
            if (set(audit["gates"]) != set(config["required_outcome_gates"])
                    or not all(value is True for value in audit["gates"].values())
                    or audit["waivers"] or audit["outcomes_used_for_model_selection"] is not False):
                raise ValueError("Outcome audit failed")
            for original, expected in audit["evidence_sha256"].items():
                portable = relative_path(manifest["audit_evidence_paths"][original])
                require_equal(final.digest(portable), expected, f"Audit evidence changed: {portable}")
            require_equal(final.digest(audit["labels_path"]), audit["labels_sha256"], "Outcome labels changed")
            heldout = final.join_outcomes(heldout, final.read_rows(audit["labels_path"]))
        report = final.report(heldout, predictions, run["scales"])
        if year == 2025:
            report["source_coverage"] = {tier: final.rates.coverage([r for r in heldout if r["verification_tier"] == tier])
                                         for tier in sorted({r["verification_tier"] for r in heldout})}
            report["outcome_audit_sha256"] = final.digest(AUDIT)
            report["prediction_seal_sha256"] = final.digest(directory / "prediction_seal.json")
        else:
            require_equal(final.digest(directory / "report.json"), run["report_sha256"], "Saved report hash mismatch")
        require_equal(report, final.read_json(directory / ("report.json" if year == 2024 else "test_report.json")),
                      "Reproduced results differ from the saved report")
        require_equal(before, {p.name: final.digest(p) for p in directory.iterdir() if p.is_file()}, "Original artifacts changed")
        results[str(year)] = {"prediction_records": len(predictions), "predictions_and_report_match": True,
                              "scores": {name: values["mean_seed_score"] for name, values in report["models"].items()}}
        print(f"{year}: {len(predictions)} predictions and complete report match exactly", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path(MANIFEST))
    args = parser.parse_args()
    if not args.manifest.is_file():
        parser.error("Artifact bundle is missing; see docs/reproduction.md for download/extraction instructions")
    final.torch.set_num_threads(1)
    final.torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        results = reproduce(final.read_json(args.manifest))
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
