"""Train rate-first GRUs with auxiliary reported-game prediction on development folds."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from phase2_models import (POSITIONS, Network, digest, load_dataset, moments, network_optimizer,
                           position_indices, tensor_features)
from player_exposure import ExposurePreprocessor, load_exposure
from rate_targets import load_labels
from run_phase2 import prepare, write_json
from run_phase5 import grouped_interval


def label_arrays(rows, labels):
    masks = np.array([labels[row["example_id"]]["mask"] for row in rows], dtype=bool)
    values = np.array([[value if mask else 0.0 for value, mask in zip(labels[row["example_id"]]["values"], observed)]
                       for row, observed in zip(rows, masks)], dtype=float)
    return values, masks


def task_values(rows, labels, mode):
    if mode not in ("totals_and_games", "rates_and_games"):
        raise ValueError("Unknown output formulation")
    values, masks = label_arrays(rows, labels)
    if mode == "totals_and_games":
        values[:, :2] *= values[:, 2:3]
    values[:, 2] = np.log(np.where(masks[:, 2], values[:, 2], 1))
    return values, masks


class TaskTransform:
    def fit(self, training, labels, mode):
        self.mode = mode
        self.mean, self.scale = [], []
        for position in POSITIONS:
            selected = [row for row in training if row["position"] == position]
            values, masks = task_values(selected, labels, mode)
            mean, scale = moments(values, masks)
            self.mean.append(mean)
            self.scale.append(scale)
        self.mean, self.scale = np.array(self.mean), np.array(self.scale)
        return self

    def targets(self, rows, labels):
        values, masks = task_values(rows, labels, self.mode)
        return ((values - self.mean[position_indices(rows)]) / self.scale[position_indices(rows)]).astype(np.float32), masks

    def inverse(self, prediction, rows):
        raw = prediction * self.scale[position_indices(rows)] + self.mean[position_indices(rows)]
        raw[:, 0] = np.maximum(raw[:, 0], 0)
        with np.errstate(over="raise", under="raise", invalid="raise"):
            games = np.minimum(np.exp(raw[:, 2]), 17.0)
        if not np.isfinite(raw).all() or np.any(games <= 0):
            raise ValueError("Invalid rate/game prediction")
        rates = raw[:, :2] / games[:, None] if self.mode == "totals_and_games" else raw[:, :2]
        return np.column_stack((rates, games))

    def metadata(self):
        return {"mode": self.mode, "mean": self.mean.tolist(), "scale": self.scale.tolist(),
                "games_link": "exp(log-game forecast), capped at 17; strictly positive, not a no-appearance probability"}


def evaluation_scales(training, labels):
    scales = []
    for position in POSITIONS:
        selected = [r for r in training if r["position"] == position and all(labels[r["example_id"]]["mask"][:2])]
        if len(selected) < 2:
            raise ValueError(f"Insufficient complete training rate labels: {position}")
        values, _ = label_arrays(selected, labels)
        scale = np.std(values[:, :2], axis=0, ddof=0)
        if not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError(f"Invalid training rate evaluation scale: {position}")
        scales.append(scale)
    return np.array(scales)


def metrics(rows, prediction, labels, scales):
    if prediction.shape != (len(rows), 3) or not np.isfinite(prediction).all() or np.any(prediction[:, 2] <= 0):
        raise ValueError("Invalid output predictions")
    values, masks = label_arrays(rows, labels)
    result, primary = {}, []
    for index, position in enumerate(POSITIONS):
        position_mask = np.array([row["position"] == position for row in rows])
        complete = position_mask & masks[:, :2].all(axis=1)
        if not complete.any():
            raise ValueError(f"No complete held-out rate pairs: {position}")
        primary.append(float((np.abs(prediction[complete, :2] - values[complete, :2]) / scales[index]).mean()))
        result[position] = {}
        for target, name in enumerate(("count_per_game", "yards_per_game", "reported_games")):
            eligible = position_mask & masks[:, target]
            if not eligible.any():
                raise ValueError(f"No evaluation labels: {position}/{name}")
            residual = prediction[eligible, target] - values[eligible, target]
            result[position][name] = {"n": int(eligible.sum()), "mae": float(np.abs(residual).mean()),
                                       "rmse": float(np.sqrt((residual ** 2).mean()))}
        total_mask = complete
        residual = (prediction[total_mask, :2] * prediction[total_mask, 2:3] - values[total_mask, :2] * values[total_mask, 2:3])
        result[position]["derived_full_season_totals"] = {
            name: {"mae": float(np.abs(residual[:, target]).mean()), "rmse": float(np.sqrt((residual[:, target] ** 2).mean()))}
            for target, name in enumerate(("count", "yards"))}
    return {"primary_rate_score": float(np.mean(primary)), "by_position": result,
            "rows": len(rows), "complete_rate_pairs": int(masks[:, :2].all(axis=1).sum())}


def predict(model, pre, transform, rows):
    model.eval()
    with torch.no_grad():
        return transform.inverse(model(tensor_features(pre, rows)).numpy(), rows)


def prepare_task(rows, fold, year, exposure, labels, variant, internal=False):
    training, heldout, base, _ = prepare(rows, fold, year, 3, False, True, internal)
    pre = ExposurePreprocessor()
    pre.__dict__.update(vars(base))
    pre.fit_exposure(training, exposure, "games_and_rates")
    transform = TaskTransform().fit(training, labels, variant)
    return training, heldout, pre, transform, evaluation_scales(training, labels)


def train(settings, pre, transform, training, labels, seed, epochs, budget, target_weights, deadline,
          validation=None, scales=None, patience=None):
    active = [row for row in training if any(labels[row["example_id"]]["mask"])]
    if not active:
        raise ValueError("No observed training labels")
    torch.manual_seed(seed)
    features = tensor_features(pre, active)
    model = Network(features["player"].shape[1], 0, settings["hidden_size"], "gru",
                    sequence_size=features["sequence"].shape[2], output_size=3)
    parameters = sum(value.numel() for value in model.parameters())
    if parameters > budget["max_parameters_per_model"]:
        raise ValueError("Rate model exceeds parameter cap")
    optimizer = network_optimizer(model, settings)
    values, masks = transform.targets(active, labels)
    positions = position_indices(active)
    weights = np.zeros_like(values)
    for position in range(4):
        for target in range(3):
            eligible = (positions == position) & masks[:, target]
            if not eligible.any():
                raise ValueError("A required training position/target has no labels")
            weights[eligible, target] = len(active) / (4 * int(eligible.sum())) * target_weights[target]
    y, weights = torch.from_numpy(values), torch.from_numpy(weights)
    generator = torch.Generator().manual_seed(seed)
    curve, best_score, best_epoch = [], math.inf, 0
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        if time.perf_counter() >= deadline:
            raise RuntimeError("Rate experiment compute allowance exhausted")
        model.train()
        total_loss = 0.0
        for indices in torch.randperm(len(active), generator=generator).split(budget["batch_size"]):
            optimizer.zero_grad()
            prediction = model({name: value[indices] for name, value in features.items()})
            losses = torch.nn.functional.huber_loss(prediction, y[indices], reduction="none", delta=1.0)
            loss = (losses * weights[indices]).sum(dim=1).mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite rate loss")
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(indices)
        point = {"epoch": epoch, "weighted_huber": total_loss / len(active)}
        if validation is not None:
            score = metrics(validation, predict(model, pre, transform, validation), labels, scales)["primary_rate_score"]
            point["validation_rate_score"] = score
            if score < best_score:
                best_score, best_epoch = score, epoch
        curve.append(point)
        if validation is not None and epoch - best_epoch >= patience:
            break
    return model, {"parameters": parameters, "epochs": len(curve), "best_epoch": best_epoch if validation is not None else epochs,
                   "optimizer_steps": len(curve) * math.ceil(len(active) / budget["batch_size"]), "curve": curve,
                   "supervised_rows": len(active), "training_rows": len(training), "seconds": time.perf_counter() - started}


def persistence(training, heldout, exposure, labels):
    medians = {}
    for position in POSITIONS:
        values, masks = label_arrays([r for r in training if r["position"] == position], labels)
        if not masks.any(axis=0).all():
            raise ValueError("Persistence has no training labels")
        medians[position] = [float(np.median(values[masks[:, target], target])) for target in range(3)]
    prediction = []
    for row in heldout:
        history = np.array(exposure[row["example_id"]]["values"], dtype=float)[:, [1, 2, 0]]
        pair = []
        for target in range(3):
            observed = history[np.isfinite(history[:, target]), target]
            pair.append(float(observed[-1]) if len(observed) else medians[row["position"]][target])
        prediction.append(pair)
    return np.array(prediction)


def score_errors(rows, prediction, labels, scales):
    values, masks = label_arrays(rows, labels)
    if not masks[:, :2].all():
        raise ValueError("Paired rate score requires complete rate pairs")
    return (np.abs(prediction[:, :2] - values[:, :2]) / scales[position_indices(rows)]).mean(axis=1)


def run(args):
    if args.output_dir.exists():
        raise FileExistsError(f"Use a new run directory: {args.output_dir}")
    config = json.loads(args.config.read_text())
    manifest, rows = load_dataset(args.dataset_dir)
    _, exposure = load_exposure(args.exposure_dir, manifest, rows)
    label_manifest, labels = load_labels(args.label_dir, manifest, rows)
    budget = manifest["config"]["compute_budget"]
    if (config["development_years"] != [2023, 2024] or config["seeds"] != [0, 1, 2] or
            config["variants"] != ["totals_and_games", "rates_and_games"] or config["target_weights"] != [0.5, 0.5, 0.1] or
            config["early_stopping_patience"] < 1 or not 1 <= config["pilot_epochs"] <= budget["max_transfer_epochs"] or config["bootstrap_repetitions"] < 1):
        raise ValueError("Invalid declared rate-first experiment")
    prior = json.loads(Path(config["prior_run"]).read_text())
    if prior["flat_sha256"] != manifest["outputs"]["flat.jsonl"]["sha256"] or prior["test_2025_evaluated"]:
        raise ValueError("Prior compute run has different data or evaluates 2025")
    consumed = prior["cumulative_development_hours"]
    if not 0 <= consumed < budget["development_device_hours"]:
        raise RuntimeError("No valid remaining development allowance")
    started = time.perf_counter()
    deadline = started + (budget["development_device_hours"] - consumed) * 3600
    prepared = {(variant, year, internal): prepare_task(rows, manifest["folds"][str(year)], year, exposure, labels, variant, internal)
                for variant in config["variants"] for year in (2023, 2024) for internal in (True, False)}
    pilot_started = time.perf_counter()
    training, val, pre, transform, scales = prepared[("rates_and_games", 2023, True)]
    _, pilot = train(config["settings"], pre, transform, training, labels, 0, config["pilot_epochs"], budget,
                     config["target_weights"], deadline, val, scales, config["early_stopping_patience"])
    pilot_seconds = time.perf_counter() - pilot_started
    steps = sum(math.ceil(sum(any(labels[row["example_id"]]["mask"]) for row in values[0]) / budget["batch_size"])
                for values in prepared.values()) * len(config["seeds"]) * budget["max_transfer_epochs"]
    estimate = steps * pilot["seconds"] / pilot["optimizer_steps"] * 2 / 3600
    cumulative_pilot = prior["cumulative_pilot_hours"] + pilot_seconds / 3600
    if estimate > (deadline - time.perf_counter()) / 3600 or cumulative_pilot > budget["pilot_device_hours"]:
        raise RuntimeError("Rate pilot exceeds remaining compute")
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "checkpoints").mkdir()
    result = {"config": config, "config_sha256": digest(args.config), "flat_sha256": prior["flat_sha256"],
              "dataset_manifest_sha256": digest(args.dataset_dir / "manifest.json"), "exposure_manifest_sha256": digest(args.exposure_dir / "manifest.json"),
              "label_manifest_sha256": digest(args.label_dir / "manifest.json"), "label_manifest": label_manifest,
              "prior_run_sha256": digest(config["prior_run"]), "prior_development_hours": consumed,
              "cumulative_pilot_hours": cumulative_pilot, "pilot": {**pilot, "estimated_hours_with_2x_margin": estimate},
              "scripts": {name: digest(Path(__file__).with_name(name)) for name in
                          ("diagnose_rate_outputs.py", "rate_targets.py", "player_exposure.py", "phase2_models.py")},
              "fits": [], "summary": {}, "test_2025_evaluated": False}
    errors, folds = {name: {} for name in ("persistence", *config["variants"])}, {}
    with (args.output_dir / "predictions.jsonl").open("w") as stream:
        for variant in ("persistence", *config["variants"]):
            by_year = {}
            for year in (2023, 2024):
                training, heldout, pre, transform, scales = prepared[("rates_and_games" if variant == "persistence" else variant, year, False)]
                paired_rows = [row for row in heldout if all(labels[row["example_id"]]["mask"][:2])]
                paired_mask = np.array([all(labels[row["example_id"]]["mask"][:2]) for row in heldout])
                folds[year] = {"rows": paired_rows}
                per_seed, games_errors, paired_errors = [], [], []
                for seed in ([0] if variant == "persistence" else config["seeds"]):
                    if variant == "persistence":
                        prediction = persistence(training, heldout, exposure, labels)
                        fit = {"variant": variant, "year": year, "seed": seed}
                    else:
                        inner_train, inner_val, inner_pre, inner_transform, inner_scales = prepared[(variant, year, True)]
                        _, inner_log = train(config["settings"], inner_pre, inner_transform, inner_train, labels, seed,
                            budget["max_transfer_epochs"], budget, config["target_weights"], deadline,
                            inner_val, inner_scales, config["early_stopping_patience"])
                        duration = inner_log["best_epoch"]
                        model, outer_log = train(config["settings"], pre, transform, training, labels, seed, duration,
                                                  budget, config["target_weights"], deadline)
                        prediction = predict(model, pre, transform, heldout)
                        path = args.output_dir / "checkpoints" / f"{variant}_{year}_s{seed}.pt"
                        torch.save({"state_dict": model.state_dict(), "settings": config["settings"], "preprocessing": pre.metadata(),
                                    "transform": transform.metadata(), "duration": duration}, path)
                        fit = {"variant": variant, "year": year, "seed": seed, "duration": duration,
                               "preprocessing": pre.metadata(), "inner_preprocessing": inner_pre.metadata(),
                               "transform": transform.metadata(), "inner_transform": inner_transform.metadata(),
                               "inner_training": inner_log, "outer_training": outer_log, "checkpoint": str(path), "checkpoint_sha256": digest(path)}
                    fit["evaluation_rate_scales_ddof0"] = scales.tolist()
                    fit["metrics"] = metrics(heldout, prediction, labels, scales)
                    result["fits"].append(fit)
                    per_seed.append(fit["metrics"]["primary_rate_score"])
                    games_errors.append(float(np.mean([fit["metrics"]["by_position"][position]["reported_games"]["mae"] for position in POSITIONS])))
                    paired_errors.append(score_errors(paired_rows, prediction[paired_mask], labels, scales))
                    for row, value in zip(heldout, prediction):
                        stream.write(json.dumps({"variant": variant, "year": year, "seed": seed, "example_id": row["example_id"],
                                                 "prediction": value.tolist()}, allow_nan=False) + "\n")
                errors[variant][year] = np.mean(paired_errors, axis=0)
                by_year[str(year)] = {"mean_rate_score": float(np.mean(per_seed)), "seed_scores": per_seed,
                                      "mean_games_mae": float(np.mean(games_errors)),
                                      "complete_rate_pairs": len(paired_rows), "heldout_rows": len(heldout)}
            result["summary"][variant] = {"by_year": by_year, "selection_score": float(np.mean([v["mean_rate_score"] for v in by_year.values()])),
                                          "reported_games_mae": float(np.mean([v["mean_games_mae"] for v in by_year.values()]))}
            write_json(args.output_dir / "run.json", result)
            print(f"{variant}: rate score {result['summary'][variant]['selection_score']:.6f}", flush=True)
    pairs = [("persistence", name) for name in config["variants"]] + [("totals_and_games", "rates_and_games")]
    result["comparisons"] = {f"{model}_minus_{reference}": {
        group: grouped_interval(folds, errors[reference], errors[model], config["bootstrap_repetitions"], group)
        for group in ("athlete", "destination")} for reference, model in pairs}
    result["predictions_sha256"] = digest(args.output_dir / "predictions.jsonl")
    result["elapsed_seconds"] = time.perf_counter() - started
    result["development_device_hours"] = (result["elapsed_seconds"] - pilot_seconds) / 3600
    result["cumulative_development_hours"] = consumed + result["development_device_hours"]
    if result["cumulative_development_hours"] > budget["development_device_hours"]:
        raise RuntimeError("Rate experiment exhausted compute allowance")
    write_json(args.output_dir / "run.json", result)
    write_json(args.output_dir / "verification.json", verify(args.output_dir, args.dataset_dir, args.exposure_dir, args.label_dir))
    lines = ["# Rate outputs and reported games", "", config["protocol"], "", "These rate scores are not comparable to the old season-total scores.", "",
             "| Model | 2023 | 2024 | Equal-year rate score |", "| --- | ---: | ---: | ---: |"]
    for name, value in result["summary"].items():
        lines.append(f"| {name} | {value['by_year']['2023']['mean_rate_score']:.6f} | {value['by_year']['2024']['mean_rate_score']:.6f} | {value['selection_score']:.6f} |")
    (args.output_dir / "summary.md").write_text("\n".join(lines) + "\n")
    return result


def verify(directory, dataset_dir, exposure_dir, label_dir):
    result = json.loads((directory / "run.json").read_text())
    manifest, rows = load_dataset(dataset_dir)
    _, exposure = load_exposure(exposure_dir, manifest, rows)
    _, labels = load_labels(label_dir, manifest, rows)
    for field, path in (("dataset_manifest_sha256", dataset_dir / "manifest.json"), ("exposure_manifest_sha256", exposure_dir / "manifest.json"),
                        ("label_manifest_sha256", label_dir / "manifest.json"), ("prior_run_sha256", Path(result["config"]["prior_run"])),
                        ("predictions_sha256", directory / "predictions.jsonl")):
        if digest(path) != result[field]:
            raise ValueError("Rate experiment source/prediction hash mismatch")
    if result["test_2025_evaluated"]:
        raise ValueError("Reserved test evaluated")
    groups = {}
    with (directory / "predictions.jsonl").open() as stream:
        for line in stream:
            record = json.loads(line)
            groups.setdefault((record["variant"], record["year"], record["seed"]), []).append(record)
    expected = {(variant, year, seed) for variant in ("persistence", *result["config"]["variants"])
                for year in (2023, 2024) for seed in ([0] if variant == "persistence" else (0, 1, 2))}
    seen, verified = set(), 0
    for fit in result["fits"]:
        key = tuple(fit[k] for k in ("variant", "year", "seed"))
        if key not in expected or key in seen:
            raise ValueError("Unexpected or duplicate rate fit")
        seen.add(key)
        variant, year, seed = key
        fold = manifest["folds"][str(year)]
        training, heldout, pre, transform, scales = prepare_task(rows, fold, year, exposure, labels,
                                                               "rates_and_games" if variant == "persistence" else variant)
        records = groups[key]
        saved_prediction = np.array([record["prediction"] for record in records])
        if variant == "persistence":
            reproduced = persistence(training, heldout, exposure, labels)
        else:
            _, _, inner_pre, inner_transform, _ = prepare_task(rows, fold, year, exposure, labels, variant, True)
            if digest(fit["checkpoint"]) != fit["checkpoint_sha256"]:
                raise ValueError("Rate checkpoint hash mismatch")
            saved = torch.load(fit["checkpoint"], weights_only=True)
            if (saved["preprocessing"] != pre.metadata() or fit["preprocessing"] != pre.metadata() or saved["transform"] != transform.metadata() or
                    fit["transform"] != transform.metadata() or fit["inner_preprocessing"] != inner_pre.metadata() or
                    fit["inner_transform"] != inner_transform.metadata() or saved["duration"] != fit["duration"] or
                    fit["duration"] != fit["inner_training"]["best_epoch"] or saved["settings"] != result["config"]["settings"]):
                raise ValueError("Rate preprocessing/transform/duration mismatch")
            features = pre.features(heldout)
            model = Network(features["player"].shape[1], 0, saved["settings"]["hidden_size"], "gru", sequence_size=13, output_size=3)
            model.load_state_dict(saved["state_dict"])
            reproduced = predict(model, pre, transform, heldout)
            verified += 1
        if ([r["example_id"] for r in records] != fold["partitions"]["heldout"] or not np.array_equal(reproduced, saved_prediction) or
                metrics(heldout, saved_prediction, labels, scales) != fit["metrics"] or fit["evaluation_rate_scales_ddof0"] != scales.tolist()):
            raise ValueError("Rate checkpoint does not reproduce rows/predictions/metrics")
    if seen != expected or set(groups) != expected:
        raise ValueError("Incomplete rate fits/predictions")
    return {"verified_checkpoints": verified, "verified_persistence_folds": 2,
            "run_sha256": digest(directory / "run.json"), "test_2025_evaluated": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "verify"))
    parser.add_argument("--config", type=Path, default=Path("config/rate_outputs.json"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/processed/phase1"))
    parser.add_argument("--exposure-dir", type=Path, default=Path("data/processed/player_exposure"))
    parser.add_argument("--label-dir", type=Path, default=Path("data/processed/rate_targets"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/rate_outputs/development"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        if args.mode == "run":
            run(args)
        else:
            print(json.dumps(verify(args.output_dir, args.dataset_dir, args.exposure_dir, args.label_dir), indent=2))


if __name__ == "__main__":
    main()
