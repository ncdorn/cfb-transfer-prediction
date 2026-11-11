"""Shared regular-season rate pieces: dataset loading, fold-local transforms, targets, loss, score, baselines.

Used by the R2 pilot and the R3/R4 runners. Every transform is fitted on rows passed in by the caller,
which must come from inside the relevant training boundary.
"""

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from torch import nn

from phase2_models import POSITIONS, Network, digest, moments, network_optimizer, player_state

FIELDS = 5  # count, yards, games_played, count_per_game, yards_per_game
SLOT_FEATURES = 2 * FIELDS + 3  # scaled values, masks, roster_present, roster_verified, offset
MODES = ("rates", "totals")


def load_dataset(directory, version="regular-season-rates-v1"):
    """Hash-verified flat view; reserved final-test rows are never returned."""
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["dataset_version"] != version:
        raise ValueError(f"Expected {version}, found {manifest['dataset_version']}")
    path = directory / "flat.jsonl"
    if digest(path) != manifest["outputs"]["flat.jsonl"]["sha256"]:
        raise ValueError("Rate dataset hash does not match its manifest")
    rows = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["outcome_label_reserved"]:
                continue
            validate_row(row, manifest["schema"]["games_max"])
            if row["example_id"] in rows:
                raise ValueError(f"Duplicate example: {row['example_id']}")
            rows[row["example_id"]] = row
    return manifest, rows


def validate_row(row, games_max):
    if row["position"] not in POSITIONS or row["season_offsets"] != [-3, -2, -1] or any(row["padding_mask"]):
        raise ValueError("Invalid position or calendar history")
    for values, masks, length in ((row["history"], row["history_mask"], 3 * FIELDS),
                                   (row["destination"], row["destination_mask"], 6),
                                   (row["targets"], row["target_mask"], 3), (row["totals"], row["totals_mask"], 2)):
        if len(values) != length or len(masks) != length:
            raise ValueError("Invalid feature or target shape")
        for value, mask in zip(values, masks):
            if mask != (value is not None) or (mask and not math.isfinite(value)):
                raise ValueError("Values and observation masks disagree")
    games = row["targets"][2]
    if row["target_mask"][2] and not 0 <= games <= games_max:
        raise ValueError("GP label outside the horizon")
    if games == 0 and any(row["target_mask"][:2]):
        raise ValueError("Zero GP must leave rates undefined")


def partition(rows, fold, name, boundary):
    """Rows of a frozen partition; every row must fall before the exclusive boundary year."""
    selected = [rows[key] for key in fold["partitions"][name]]
    if not selected:
        raise ValueError(f"Empty partition: {name}")
    if any(r["outcome_year"] >= boundary for r in selected):
        raise ValueError(f"Temporal boundary violated: {name}")
    return selected


def position_indices(rows):
    return np.array([POSITIONS.index(r["position"]) for r in rows])


def rate_pair(row, variant="all_accepted"):
    return all(row["target_mask"][:2]) and not (variant == "excluding_numerator_disagreement"
                                                 and row["numerator_disagreement"])


def evaluation_scales(rows, minimum=2, variant="all_accepted"):
    """Population (ddof=0) rate scales by position from complete training rate pairs."""
    scales = []
    for position in POSITIONS:
        pairs = np.array([r["targets"][:2] for r in rows if r["position"] == position and rate_pair(r, variant)])
        if len(pairs) < minimum:
            raise ValueError(f"{position}: {len(pairs)} training rate pairs (< {minimum})")
        scale = pairs.std(axis=0, ddof=0)
        if not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError(f"{position}: invalid rate scale {scale}")
        scales.append(scale)
    return np.array(scales)


class RatePreprocessor:
    """History moments by position from player rows; destination moments from transfer rows."""

    def fit(self, player_rows, transfer_rows, history_length, context):
        if history_length not in (1, 3):
            raise ValueError("History must contain one or three calendar seasons")
        self.history_length, self.context = history_length, context
        width = FIELDS * history_length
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
        length, width = self.history_length, FIELDS * self.history_length
        values = np.array([r["history"][-width:] for r in rows], dtype=float)
        masks = np.array([r["history_mask"][-width:] for r in rows])
        scaled = np.where(masks, (values - self.mean[positions]) / self.scale[positions], 0)
        sequence = np.concatenate((scaled.reshape(-1, length, FIELDS), masks.reshape(-1, length, FIELDS),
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

    def tabular(self, rows):
        features = self.features(rows)
        return np.concatenate((features["player"], features["destination"]), axis=1)

    def metadata(self):
        return {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in vars(self).items()}


def task_values(rows, mode):
    """Raw (count, yards, log1p G) targets and masks. Totals share the rate models' GP-labeled rows."""
    if mode not in MODES:
        raise ValueError(f"Unknown output mode: {mode}")
    games_mask = np.array([r["target_mask"][2] for r in rows], dtype=bool)
    if mode == "rates":
        masks = np.array([r["target_mask"][:2] for r in rows], dtype=bool)
        values = [r["targets"][:2] for r in rows]
    else:
        masks = np.array([r["totals_mask"] for r in rows], dtype=bool) & games_mask[:, None]
        values = [r["totals"] for r in rows]
    values = np.array([[v if m else 0.0 for v, m in zip(pair, mask)] for pair, mask in zip(values, masks)])
    games = np.log1p(np.array([r["targets"][2] if r["target_mask"][2] else 0.0 for r in rows]))
    return np.column_stack((values, games)), np.column_stack((masks, games_mask))


def supervised(rows):
    """Rows with an accepted GP label: the shared training rows of every rate/totals formulation."""
    return [r for r in rows if r["target_mask"][2]]


class TargetTransform:
    def fit(self, rows, mode, games_max):
        self.mode, self.games_max = mode, games_max
        self.mean, self.scale = [], []
        for position in POSITIONS:
            values, masks = task_values([r for r in rows if r["position"] == position], mode)
            mean, scale = moments(values, masks)
            self.mean.append(mean)
            self.scale.append(scale)
        self.mean, self.scale = np.array(self.mean), np.array(self.scale)
        return self

    def targets(self, rows):
        values, masks = task_values(rows, self.mode)
        positions = position_indices(rows)
        return ((values - self.mean[positions]) / self.scale[positions]).astype(np.float32), masks

    def inverse(self, prediction, rows):
        """(count or count/G, yards or yards/G, G); G = expm1 clipped to [0, games_max]."""
        positions = position_indices(rows)
        raw = prediction * self.scale[positions] + self.mean[positions]
        raw[:, 0] = np.maximum(raw[:, 0], 0)
        raw[:, 2] = np.clip(np.expm1(np.clip(raw[:, 2], None, math.log1p(self.games_max))), 0, self.games_max)
        if not np.isfinite(raw).all():
            raise ValueError("Nonfinite predictions")
        return raw

    def metadata(self):
        return {"mode": self.mode, "games_max": self.games_max, "mean": self.mean.tolist(),
                "scale": self.scale.tolist()}


def weighted_huber(prediction, target, mask, weights, delta=1.0):
    """Sum over targets of weight x mean Huber over observed rows; unobserved targets contribute zero."""
    if not mask.any():
        raise ValueError("Training batch has no observed targets")
    loss = nn.functional.huber_loss(prediction, target, reduction="none", delta=delta)
    total = prediction.new_zeros(())
    for j, weight in enumerate(weights):
        if mask[:, j].any():
            total = total + weight * loss[mask[:, j], j].mean()
    return total


def rate_metrics(rows, rates, games, scales, variant="all_accepted"):
    """Primary rate score on complete rate pairs plus raw rate and GP errors."""
    if rates.shape != (len(rows), 2) or games.shape != (len(rows),) or not np.isfinite(rates).all():
        raise ValueError("Invalid prediction shape or values")
    result, components = {}, []
    for index, position in enumerate(POSITIONS):
        selected = [i for i, r in enumerate(rows) if r["position"] == position]
        pairs = [i for i in selected if rate_pair(rows[i], variant)]
        if not pairs:
            raise ValueError(f"No complete held-out rate pairs: {position}")
        truth = np.array([rows[i]["targets"][:2] for i in pairs])
        errors = rates[pairs] - truth
        components.extend(np.abs(errors).mean(axis=0) / scales[index])
        observed = [i for i in selected if rows[i]["target_mask"][2]]
        game_errors = games[observed] - np.array([rows[i]["targets"][2] for i in observed])
        result[position] = {"rate_pairs": len(pairs),
                            **{t: {"mae": float(np.abs(errors[:, j]).mean()),
                                   "rmse": float(np.sqrt((errors[:, j] ** 2).mean()))}
                               for j, t in enumerate(("count_per_game", "yards_per_game"))},
                            "games_played": {"n": len(observed),
                                             "mae": float(np.abs(game_errors).mean()) if observed else None}}
    return {"primary_rate_score": float(np.mean(components)), "by_position": result}


def build_network(settings, features, family):
    """Three-output (count, yards, log1p G) network sized from preprocessed features."""
    return Network(features["player"].shape[1], features["destination"].shape[1], settings["hidden_size"], family,
                   fusion_hidden_layers=settings.get("fusion_hidden_layers", 1),
                   player_hidden_layers=settings.get("player_hidden_layers", 2),
                   sequence_size=features["sequence"].shape[2], output_size=3)


def train(settings, pre, transform, training, seed, epochs, budget, target_weights, family="mlp",
          validation=None, scales=None, patience=None, deadline=None, initial_player_state=None, delta=1.0,
          validation_games=None):
    """Masked weighted Huber training on GP-labeled rows; optional rate-score early stopping.

    Totals models select durations on rates converted with the shared converter (validation_games)."""
    rows = supervised(training)
    if not rows:
        raise ValueError("No supervised rows")
    torch.manual_seed(seed)
    features = {k: torch.from_numpy(v) for k, v in pre.features(rows).items()}
    model = build_network(settings, features, family)
    if initial_player_state is not None:
        if set(initial_player_state) != set(player_state(model)):
            raise ValueError("Pretraining state must contain exactly the player encoder and missing-history weights")
        model.load_state_dict({**model.state_dict(), **initial_player_state})
    parameters = sum(p.numel() for p in model.parameters())
    if parameters > budget["max_parameters_per_model"]:
        raise ValueError(f"Model has {parameters} parameters; cap is {budget['max_parameters_per_model']}")
    optimizer = network_optimizer(model, settings)
    values, masks = transform.targets(rows)
    y, mask = torch.from_numpy(values), torch.from_numpy(masks)
    generator = torch.Generator().manual_seed(seed)
    curve, best_epoch, best_score, started = [], 0, math.inf, time.perf_counter()
    for epoch in range(1, epochs + 1):
        if deadline is not None and time.perf_counter() >= deadline:
            raise RuntimeError("Compute budget exhausted")
        model.train()
        total, batches = 0.0, 0
        for indices in torch.randperm(len(rows), generator=generator).split(budget["batch_size"]):
            optimizer.zero_grad()
            loss = weighted_huber(model({k: v[indices] for k, v in features.items()}), y[indices], mask[indices],
                                  target_weights, delta)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            loss.backward()
            optimizer.step()
            total, batches = total + float(loss.detach()), batches + 1
        record = {"epoch": epoch, "weighted_huber": total / batches}
        if validation is not None:
            rates, games = predict_rates(model, pre, transform, validation, validation_games)
            record["validation_rate_score"] = rate_metrics(validation, rates, games, scales)["primary_rate_score"]
            if record["validation_rate_score"] < best_score:
                best_epoch, best_score = epoch, record["validation_rate_score"]
        curve.append(record)
        if validation is not None and epoch - best_epoch >= patience:
            break
    return model, {"parameters": parameters, "epochs": len(curve),
                   "best_epoch": best_epoch if validation is not None else epochs,
                   "optimizer_steps": len(curve) * math.ceil(len(rows) / budget["batch_size"]),
                   "supervised_rows": len(rows), "training_rows": len(training),
                   "seconds": time.perf_counter() - started, "curve": curve}


def predict_raw(model, pre, transform, rows):
    model.eval()
    with torch.no_grad():
        output = model({k: torch.from_numpy(v) for k, v in pre.features(rows).items()}).numpy()
    return transform.inverse(output.astype(np.float64), rows)


def predict_rates(model, pre, transform, rows, converter_games=None):
    """Rates and the model's own GP. Totals models need the shared converter's positive GP forecast."""
    raw = predict_raw(model, pre, transform, rows)
    if transform.mode == "rates":
        return raw[:, :2], raw[:, 2]
    if converter_games is None:
        raise ValueError("Totals forecasts require the shared converter's GP forecast")
    return totals_to_rates(raw[:, :2], converter_games), raw[:, 2]


def totals_to_rates(totals, games):
    if games.shape != (len(totals),) or not np.isfinite(games).all() or np.any(games < 1):
        raise ValueError("Converter GP must be finite and at least one game")
    return totals / games[:, None]


def persistence(training, rows):
    """Last observed history rate/GP per target; else the transfer-training position median."""
    medians = {}
    for position in POSITIONS:
        selected = [r for r in training if r["position"] == position]
        pairs = [r["targets"][:2] for r in selected if rate_pair(r)]
        games = [r["targets"][2] for r in selected if r["target_mask"][2]]
        if not pairs or not games:
            raise ValueError(f"No persistence training labels for {position}")
        medians[position] = [float(np.median([p[0] for p in pairs])), float(np.median([p[1] for p in pairs])),
                             float(np.median(games))]
    output = []
    for row in rows:
        values = []
        for field, target in ((3, 0), (4, 1), (2, 2)):  # count/G, yards/G, GP within each slot
            observed = [row["history"][s * FIELDS + field] for s in range(3) if row["history_mask"][s * FIELDS + field]]
            values.append(observed[-1] if observed else medians[row["position"]][target])
        output.append(values)
    output = np.array(output, dtype=float)
    return output[:, :2], output[:, 2], medians


class GamesConverter:
    """Shared preseason GP forecast for totals-to-rate conversion: ridge on log G over verified G > 0."""

    def fit(self, training, alpha, games_max):
        rows = [r for r in training if r["target_mask"][2] and r["targets"][2] > 0]
        if len({r["position"] for r in rows}) != len(POSITIONS):
            raise ValueError("Converter training lacks a position")
        self.alpha, self.games_max = alpha, games_max
        self.pre = RatePreprocessor().fit(training, training, 3, True)
        self.model = Ridge(alpha=alpha).fit(self.pre.tabular(rows), np.log([r["targets"][2] for r in rows]))
        self.fit_rows = len(rows)
        return self

    def predict(self, rows):
        games = np.clip(np.exp(self.model.predict(self.pre.tabular(rows))), 1, self.games_max)
        if not np.isfinite(games).all():
            raise ValueError("Nonfinite converter forecast")
        return games


def select_converter(internal_training, internal_validation, training, alphas, games_max):
    """Choose alpha by internal-validation raw-games MAE (GP error only), then refit on transfer training."""
    observed = [r for r in internal_validation if r["target_mask"][2]]
    truth = np.array([r["targets"][2] for r in observed])
    candidates = []
    for alpha in alphas:
        forecast = GamesConverter().fit(internal_training, alpha, games_max).predict(observed)
        candidates.append({"alpha": alpha, "internal_validation_games_mae": float(np.abs(forecast - truth).mean())})
    chosen = min(candidates, key=lambda c: c["internal_validation_games_mae"])  # ties keep candidate order
    return GamesConverter().fit(training, chosen["alpha"], games_max), {"candidates": candidates, "selected": chosen}


def fit_tabular(family, settings, pre, transform, training, seed, iterations):
    """One regressor per target (count/G, yards/G, log1p G) on its observed, position-standardized rows."""
    x = pre.tabular(training)
    y, masks = transform.targets(training)
    models = []
    for j in range(3):
        if not masks[:, j].any():
            raise ValueError(f"No observed training rows for target {j}")
        model = (Ridge(**settings) if family == "ridge" else HistGradientBoostingRegressor(
            **settings, max_iter=iterations, early_stopping=False, random_state=seed))
        models.append(model.fit(x[masks[:, j]], y[masks[:, j], j]))
    return models


def predict_tabular(models, pre, transform, rows):
    raw = transform.inverse(np.column_stack([m.predict(pre.tabular(rows)) for m in models]), rows)
    return raw[:, :2], raw[:, 2]


def tree_duration(models, pre, transform, validation, scales):
    """Shared boosted-tree iteration count chosen by the validation rate score over staged predictions."""
    x = pre.tabular(validation)
    staged = [list(m.staged_predict(x)) for m in models]
    if any(len(s) != m.max_iter for s, m in zip(staged, models)):
        raise ValueError("Boosted trees stopped before their iteration ceiling")
    curve = []
    for iteration, values in enumerate(zip(*staged), 1):
        raw = transform.inverse(np.column_stack(values), validation)
        curve.append({"iteration": iteration, "validation_rate_score":
                      rate_metrics(validation, raw[:, :2], raw[:, 2], scales)["primary_rate_score"]})
    best = min(range(len(curve)), key=lambda i: curve[i]["validation_rate_score"])  # ties keep the shorter fit
    return best + 1, curve
