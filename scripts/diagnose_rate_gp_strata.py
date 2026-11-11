"""Post hoc R4 diagnostic: totals-space (normalized yards) error stratified by realized regular-season GP.

Not part of any frozen contract; no model is fit or retuned. Rebuilds the R4 original-forecast comparison
inputs through the same verification path and splits the original totals cohort by realized outcome GP.
Realized GP only stratifies rows; it is never an input. Buckets were declared before computing: unknown, 0,
1-3, 4-6, 7-9, 10-14. 2025 is never touched.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from phase2_models import POSITIONS, digest
from run_rates import converters, fold_data, write_json
from run_rates_r4 import load_inputs, original_forecasts, r3_predictions, seed_arrays

BUCKETS = {"unknown": None, "0": (0, 0), "1-3": (1, 3), "4-6": (4, 6), "7-9": (7, 9), "10-14": (10, 14)}
ORIGINAL = "gru_scratch_h3_player"
NEW = ["boosted_tree_h3_destination", "gru_pretrained_h3_destination", "gru_h3_player", "persistence"]
REPS = 1000


def bucket_of(row):
    if not row["target_mask"][2]:
        return "unknown"
    g = row["targets"][2]
    for name, span in BUCKETS.items():
        if span and span[0] <= g <= span[1]:
            return name
    raise ValueError(f"GP {g} outside declared buckets")


def balanced(cells):
    """Mean over present (year, position) cells of the cell mean."""
    return float(np.mean([v.mean() for _, v in cells]))


def athlete_interval(cells):
    """Paired athlete cluster bootstrap over present cells, equal cell weights (R4 rule minus all-positions)."""
    names = sorted({g for groups, _ in cells for g in groups})
    index = {n: i for i, n in enumerate(names)}
    counts = np.column_stack([np.bincount([index[g] for g in gs], minlength=len(names)) for gs, _ in cells])
    sums = np.column_stack([np.bincount([index[g] for g in gs], weights=v, minlength=len(names)) for gs, v in cells])
    rng = np.random.default_rng(0)
    w = np.stack([np.bincount(rng.integers(len(names), size=len(names)), minlength=len(names)) for _ in range(REPS)])
    den = w @ counts
    valid = (den > 0).all(axis=1)
    if valid.sum() < 0.95 * REPS or min(len(g) for g, _ in cells) < 2:
        return None, int(valid.sum())  # unsupported: no interval reported
    samples = ((w[valid] @ sums) / den[valid]).mean(axis=1)
    return np.quantile(samples, [0.025, 0.975]).tolist(), int(valid.sum())


def run(args):
    if args.output.exists():
        raise FileExistsError(f"Use a new output path to preserve previous runs: {args.output}")
    config, dev, _, manifest, rows, r3 = load_inputs(args.config)
    years = dev["development_years"]
    folds = {y: fold_data(manifest, rows, y, manifest["config"]["scale_min_training_rate_pairs"]) for y in years}
    ctx = {"config": dev, "transforms": {}, "folds": folds}
    for y in years:
        if json.loads(json.dumps(converters(ctx, y))) != r3["converters"][str(y)]:
            raise ValueError(f"{y}: converter differs from R3")
    original = original_forecasts(config, rows)
    groups = r3_predictions(Path(config["development_run"]).parent)
    selected = r3["selected"]

    data = {}
    for y in years:
        held = folds[y]["part"]["heldout"]
        orig_rows = [original["rows"][k] for k in original["manifest"]["folds"][str(y)]["partitions"]["heldout"]]
        if [r["example_id"] for r in orig_rows] != [r["example_id"] for r in held]:
            raise ValueError("Held-out rows differ")
        scales = original["manifest"]["folds"][str(y)]["evaluation_yards_scales_ddof0"]
        truth = np.array([r["targets"][1] for r in orig_rows])
        s = np.array([scales[r["position"]] for r in orig_rows])
        conv = folds[y]["converter_heldout"]
        preds = {"original": np.array(original["models"][ORIGINAL]["totals"][y])[:, :, 1]}
        for v in NEW:
            rates = seed_arrays(groups, v, selected[v]["configuration_index"], y, held)
            preds[v] = np.array([r[:, 1] * conv for r in rates])
        data[y] = {"rows": held, "truth": truth, "scale": s, "conv": conv,
                   "abs": {k: np.mean(np.abs(p - truth) / s, axis=0) for k, p in preds.items()},
                   "signed": {k: np.mean((p - truth) / s, axis=0) for k, p in preds.items()},
                   "bucket": np.array([bucket_of(r) for r in held])}

    out = {"note": "post hoc; realized GP stratifies only; not a frozen contract", "test_2025_evaluated": False,
           "config_sha256": digest(args.config), "r4_report_sha256": digest(args.r4_report),
           "script_sha256": digest(Path(__file__)), "buckets": {}, "all_check": {
        k: {str(y): balanced([(None, data[y]["abs"][k][np.array([r["position"] == p for r in data[y]["rows"]])])
                              for p in POSITIONS]) for y in years} for k in ["original", *NEW]}}
    for b in BUCKETS:
        entry = {"rows": {str(y): int((data[y]["bucket"] == b).sum()) for y in years}}
        cells = {}
        for y in years:
            for p in POSITIONS:
                m = (data[y]["bucket"] == b) & np.array([r["position"] == p for r in data[y]["rows"]])
                if m.any():
                    cells[(y, p)] = m
        if not cells:
            continue
        entry["cells"] = len(cells)
        entry["min_cell_rows"] = int(min(m.sum() for m in cells.values()))
        entry["row_pooled_score"] = {k: float(np.concatenate([data[y]["abs"][k][m] for (y, _), m in cells.items()]).mean())
                                     for k in ["original", *NEW]}
        entry["score"] = {k: balanced([(None, data[y]["abs"][k][m]) for (y, _), m in cells.items()])
                          for k in ["original", *NEW]}
        entry["signed_bias"] = {k: balanced([(None, data[y]["signed"][k][m]) for (y, _), m in cells.items()])
                                for k in ["original", *NEW]}
        gp = [(data[y]["conv"][m], np.array([r["targets"][2] for r in np.array(data[y]["rows"], dtype=object)[m]]))
              for (y, _), m in cells.items()]
        entry["mean_converter_gp"] = float(np.mean(np.concatenate([c for c, _ in gp])))
        if b != "unknown":
            entry["mean_realized_gp"] = float(np.mean(np.concatenate([g for _, g in gp])))
        entry["new_minus_original"] = {}
        for v in NEW:
            if v == "persistence":
                continue
            diff_cells = [([r["player_id"] for r, k in zip(data[y]["rows"], m) if k],
                           data[y]["abs"][v][m] - data[y]["abs"]["original"][m]) for (y, _), m in cells.items()]
            ci, valid = athlete_interval(diff_cells)
            pooled = [(sum((g for g, _ in diff_cells), []), np.concatenate([d for _, d in diff_cells]))]
            pci, _ = athlete_interval(pooled)
            entry["new_minus_original"][v] = {"cell_balanced": balanced(diff_cells), "cell_balanced_athlete_95": ci,
                                              "cell_valid_draws": valid, "row_pooled": float(pooled[0][1].mean()),
                                              "row_pooled_athlete_95": pci}
        out["buckets"][b] = entry
    r4 = json.loads(args.r4_report.read_text())["original_comparison"]["totals"]
    for k, got in out["all_check"].items():
        key = f"original:{ORIGINAL}" if k == "original" else f"new:{k}"
        for y in years:
            if not np.isclose(got[str(y)], r4[key][str(y)]["normalized_yards_score"], rtol=1e-12, atol=0):
                raise ValueError(f"{k} {y}: does not reproduce R4 totals score")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/regular_season_rates_r4.json"))
    parser.add_argument("--r4-report", type=Path, default=Path("outputs/regular_season_rates/r4/report.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/regular_season_rates/r4_gp_strata/report.json"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args)


if __name__ == "__main__":
    main()
