"""Constant-median baseline: every held-out player gets the transfer-training median for their position.

Offline and post hoc. Scores the frozen 2023/2024 development folds of the original totals benchmark
(retrospective-v1, main and athlete-purged) and the regular-season rate benchmark (regular-season-rates-v1)
with the same scoring code and scales as the archived runs. Persistence is refitted alongside as a
consistency check against published scores. No model is trained or selected; 2025 is never loaded.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import phase2_models
import rate_models
import run_rates_r4 as r4
from phase2_models import POSITIONS, digest
from run_phase5 import purged_fold

YEARS = (2023, 2024)
RATE_VARIANTS = ("all_accepted", "excluding_numerator_disagreement")


def position_medians(training, values):
    """Median of values(row) -> list over each target, by position; fails on an absent position."""
    medians = {}
    for position in POSITIONS:
        selected = [values(r) for r in training if r["position"] == position]
        selected = [v for v in selected if v is not None]
        if not selected:
            raise ValueError(f"No training labels for {position}")
        medians[position] = [float(m) for m in np.median(np.array(selected, dtype=float), axis=0)]
    return medians


def constant(rows, medians):
    return np.array([medians[r["position"]] for r in rows], dtype=float)


def totals_pair(row):
    return row["targets"] if all(row["target_mask"]) else None


def totals(directory):
    manifest, rows = phase2_models.load_dataset(directory)
    result = {}
    for setting in ("main", "athlete_purged"):
        years = {}
        for year in YEARS:
            fold = manifest["folds"][str(year)]
            if setting == "athlete_purged":
                fold = purged_fold(rows, fold, year)
            training = phase2_models.partition(rows, fold, "transfer_train", year)
            heldout = phase2_models.partition(rows, fold, "heldout", year + 1)
            scales = fold["evaluation_yards_scales_ddof0"]
            medians = position_medians(training, totals_pair)
            years[year] = {
                "medians": medians,
                "constant_median": phase2_models.metrics(heldout, constant(heldout, medians), scales),
                "persistence": phase2_models.metrics(heldout, phase2_models.persistence(training, heldout)[0], scales)}
        result[setting] = summarize(years, "primary_score")
    return {"dataset_sha256": manifest["outputs"]["flat.jsonl"]["sha256"], **result}


def rate_slices(directory, manifest, cohorts, predictions, r4_config, r4_report):
    """R4 slice S (full-cohort all_accepted scales); refitted persistence must reproduce R4's slice scores."""
    declared = json.loads(r4_config.read_text())["slices"]
    archived = json.loads(r4_report.read_text())["slices"]
    source_path = directory / "source.jsonl"
    if digest(source_path) != manifest["outputs"]["source.jsonl"]["sha256"]:
        raise ValueError("source.jsonl does not match the dataset manifest")
    ids = {r["example_id"] for y in YEARS for r in cohorts[y]["rows"]}
    tier = {}
    for line in source_path.open():
        record = json.loads(line)
        if record["example_id"] in ids:
            tier[record["example_id"]] = record["games_tier"]
    # Same definitions as run_rates_r4.report (inline there, so restated here and checked against its report).
    definitions = {"all": lambda r: True, "complete_input": r4.complete_input,
                   **{f"history_{d}": (lambda d: lambda r: min(r4.history_depth(r), 2) == d)(d) for d in (0, 1, 2)},
                   **{f"tier_{t}": (lambda t: lambda r: tier[r["example_id"]] == t)(t) for t in declared["source_tier"]},
                   **{f"games_{k}": (lambda lo, hi: lambda r: lo <= r["targets"][2] <= hi)(*b)
                      for k, b in declared["outcome_games"].items()}}
    if list(definitions) != list(archived):
        raise ValueError("Slice definitions differ from the R4 report")
    out = {}
    for label, keep in definitions.items():
        out[label] = {}
        for year in YEARS:
            rows, scales = cohorts[year]["rows"], cohorts[year]["scales"]
            mask = np.array([keep(r) for r in rows])
            subset = [r for r, k in zip(rows, mask) if k]
            scores = {m: r4.slice_score(subset, r4.normalized(rows, [p], scales)[mask]) for m, p in predictions[year].items()}
            reference = archived[label][str(year)]
            published = reference["models"]["persistence"]["score"]
            if len(subset) != reference["rows"] or (scores["persistence"] is None) != (published is None) or (
                    published is not None and not np.isclose(scores["persistence"], published, rtol=1e-9, atol=0)):
                raise ValueError(f"Slice {label} {year} does not reproduce R4 persistence")
            out[label][str(year)] = {"rows": len(subset), **scores}
    return out


def rates(directory, r4_config, r4_report):
    manifest, rows = rate_models.load_dataset(directory)
    years, cohorts, slice_predictions = {}, {}, {}
    for year in YEARS:
        fold = manifest["folds"][str(year)]
        training = rate_models.partition(rows, fold, "transfer_train", year)
        heldout = rate_models.partition(rows, fold, "heldout", year + 1)
        if any(r["outcome_year"] != year for r in heldout):
            raise ValueError(f"Held-out rows outside {year}")
        # Training medians use every accepted rate pair, as persistence does; the numerator-disagreement
        # sensitivity changes only the scoring cohort and scales.
        rate_med = position_medians(training, lambda r: r["targets"][:2] if rate_models.rate_pair(r) else None)
        gp_med = position_medians(training, lambda r: [r["targets"][2]] if r["target_mask"][2] else None)
        medians = {p: rate_med[p] + gp_med[p] for p in POSITIONS}
        predicted = constant(heldout, medians)
        persisted_rates, persisted_games, _ = rate_models.persistence(training, heldout)
        observed = [i for i, r in enumerate(heldout) if r["target_mask"][2]]
        truth = np.array([heldout[i]["targets"][2] for i in observed])
        # Pooled over every held-out GP label, matching the R3 summary's GP MAE.
        years[year] = {"medians": medians, "pooled_games_mae": {
            "constant_median": float(np.abs(predicted[observed, 2] - truth).mean()),
            "persistence": float(np.abs(persisted_games[observed] - truth).mean())}}
        pairs = [i for i, r in enumerate(heldout) if rate_models.rate_pair(r)]
        slice_predictions[year] = {"constant_median": predicted[pairs, :2], "persistence": persisted_rates[pairs]}
        for variant in RATE_VARIANTS:
            scale = fold["evaluation_rate_scales_ddof0"][variant]
            scales = np.array([[scale[p]["count_per_game"], scale[p]["yards_per_game"]] for p in POSITIONS])
            if variant == "all_accepted":
                cohorts[year] = {"rows": [heldout[i] for i in pairs], "scales": scales}
            years[year][variant] = {
                "constant_median": rate_models.rate_metrics(heldout, predicted[:, :2], predicted[:, 2], scales, variant),
                "persistence": rate_models.rate_metrics(heldout, persisted_rates, persisted_games, scales, variant)}
    result = {"dataset_sha256": manifest["outputs"]["flat.jsonl"]["sha256"]}
    for variant in RATE_VARIANTS:
        result[variant] = summarize({y: years[y][variant] for y in YEARS}, "primary_rate_score")
    result["medians"] = {str(y): years[y]["medians"] for y in YEARS}
    result["pooled_games_mae"] = {str(y): years[y]["pooled_games_mae"] for y in YEARS}
    result["r4_slices"] = rate_slices(directory, manifest, cohorts, slice_predictions, r4_config, r4_report)
    return result


def summarize(years, key):
    out = {"by_year": {str(y): years[y] for y in YEARS}}
    for model in ("constant_median", "persistence"):
        scores = [years[y][model][key] for y in YEARS]
        out[model] = {"scores": dict(zip(map(str, YEARS), scores)), "equal_year_mean": float(np.mean(scores))}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--totals-dir", type=Path, default=Path("data/processed/phase1"))
    parser.add_argument("--rates-dir", type=Path, default=Path("data/processed/regular_season_rates/rates-v1"))
    parser.add_argument("--r4-config", type=Path, default=Path("config/regular_season_rates_r4.json"))
    parser.add_argument("--r4-report", type=Path, default=Path("outputs/regular_season_rates/r4/report.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/constant_median_baseline/report.json"))
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite {args.output}")
    report = {"script_sha256": digest(Path(__file__)), "r4_report_sha256": digest(args.r4_report),
              "test_2025_evaluated": False, "totals": totals(args.totals_dir),
              "rates": rates(args.rates_dir, args.r4_config, args.r4_report)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    for setting in ("main", "athlete_purged"):
        t = report["totals"][setting]
        print(f"totals {setting}:", {m: t[m] for m in ("constant_median", "persistence")})
    for variant in RATE_VARIANTS:
        r = report["rates"][variant]
        print(f"rates {variant}:", {m: r[m] for m in ("constant_median", "persistence")})
    print("rates pooled GP MAE:", report["rates"]["pooled_games_mae"])


if __name__ == "__main__":
    main()
