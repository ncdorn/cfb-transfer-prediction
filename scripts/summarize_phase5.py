"""Verify Phase 5 checkpoints and reproduce development reports without retraining."""

import argparse
import json
from pathlib import Path

import torch
from threadpoolctl import threadpool_limits

from phase2_models import digest, load_dataset
from run_phase2 import write_json
from run_phase5 import (analyze, freeze, human_benchmark, load_sources, selected_suite,
                        verify, write_summary)


def summarize(directory, dataset_dir):
    verification = verify(directory, dataset_dir)
    result = json.loads((directory / "run.json").read_text())
    config = result["config"]
    manifest, rows = load_dataset(dataset_dir)
    sources, candidates, arrays = load_sources(config, manifest, rows)
    suite = selected_suite(candidates)
    frozen = json.loads((directory / "frozen_contract.json").read_text())
    expected = freeze(candidates, suite, config)
    if any(frozen.get(key) != value for key, value in expected.items()):
        raise ValueError("Recomputed selection/durations differ from the frozen contract")
    audit = json.loads(Path(config["human_audit"]).read_text())
    humans = human_benchmark(audit, manifest, rows, suite, arrays, config["bootstrap_repetitions"])
    original_suite = selected_suite({name: candidate for name, candidate in candidates.items()
                                    if candidate["source_dir"] in config["source_runs"][:3]})
    report = {"run_sha256": digest(directory / "run.json"), "script_sha256": digest(__file__),
              "analysis_script_sha256": digest(Path(__file__).with_name("run_phase5.py")),
              "source_runs": sources, "suite": suite, "original_suite": original_suite,
              "candidates": candidates, "human_benchmark": humans,
              "analysis": analyze(manifest, rows, suite, arrays, config["bootstrap_repetitions"]),
              "original_matched_analysis": analyze(manifest, rows, original_suite, arrays, config["bootstrap_repetitions"]),
              "test_2025_evaluated": False}
    write_json(directory / "report.json", report)
    write_summary(directory / "summary.md", {**result, **report}, frozen)
    write_json(directory / "verification.json", {**verification, "report_sha256": digest(directory / "report.json")})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("outputs/phase5/development"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/processed/phase1"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        summarize(args.run_dir, args.dataset_dir)


if __name__ == "__main__":
    main()
