"""Fold-local features, conventional models, and compact neural regression heads."""

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from torch import nn


POSITIONS = ("QB", "RB", "WR", "TE")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_dataset(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["dataset_version"] != "retrospective-v1":
        raise ValueError("Phase 2 requires the frozen retrospective-v1 dataset")
    path = directory / "flat.jsonl"
    if digest(path) != manifest["outputs"][path.name]["sha256"]:
        raise ValueError("Dataset hash does not match the Phase 1 manifest")
    rows = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            # Reserved test labels are never passed to the experiment code.
            if row["outcome_year"] >= 2025:
                continue
            key = row["example_id"]
            if key in rows:
                raise ValueError(f"Duplicate example: {key}")
            validate_row(row)
            rows[key] = row
    return manifest, rows


def validate_row(row):
    if row["position"] not in POSITIONS or row["season_offsets"] != [-3, -2, -1]:
        raise ValueError("Invalid position or calendar history")
    if any(row["padding_mask"]):
        raise ValueError("retrospective-v1 has no inferred pre-career padding")
    for values, masks, length in ((row["history"], row["history_mask"], 6),
                                   (row["destination"], row["destination_mask"], 6),
                                   (row["targets"], row["target_mask"], 2)):
        if len(values) != length or len(masks) != length:
            raise ValueError("Invalid feature or target shape")
        for value, mask in zip(values, masks):
            if mask != (value is not None) or (mask and not math.isfinite(value)):
                raise ValueError("Values and observation masks disagree")
    if len(row["roster_present"]) != 3 or len(row["roster_verified"]) != 3:
        raise ValueError("Invalid roster flag shape")


def partition(rows, fold, name, year):
    selected = [rows[key] for key in fold["partitions"][name]]
    if not selected:
        raise ValueError(f"Empty partition: {name}")
    if any(r["outcome_year"] >= year for r in selected):
        raise ValueError(f"Temporal boundary violated: {name}")
    return selected


def position_indices(rows):
    return np.array([POSITIONS.index(r["position"]) for r in rows])


def targets(rows):
    masks = np.array([r["target_mask"] for r in rows], dtype=bool)
    values = np.array([[v if m else 0.0 for v, m in zip(r["targets"], r["target_mask"])]
                       for r in rows], dtype=np.float64)
    return values, masks


def moments(values, masks):
    """Mean imputation is explicit; constant observed columns use unit scale."""
    if np.any(masks.sum(axis=0) == 0):
        raise ValueError("A fitted feature/target column has no observations")
    mean = (np.where(masks, values, 0).sum(axis=0) / masks.sum(axis=0))
    variance = np.where(masks, (values - mean) ** 2, 0).sum(axis=0) / masks.sum(axis=0)
    scale = np.sqrt(variance)
    scale[scale == 0] = 1.0
    return mean, scale


class Preprocessor:
    """History and target moments by position; destination moments from transfers only."""

    def fit(self, player_rows, transfer_rows, history_length, context):
        if history_length not in (1, 3):
            raise ValueError("History must contain one or three calendar seasons")
        self.history_length, self.context = history_length, context
        self.history_mean, self.history_scale = [], []
        self.target_mean, self.target_scale = [], []
        for position in POSITIONS:
            selected = [r for r in player_rows if r["position"] == position]
            history = np.array([r["history"][-2 * history_length:] for r in selected], dtype=float)
            masks = np.array([r["history_mask"][-2 * history_length:] for r in selected])
            mean, scale = moments(history, masks)
            self.history_mean.append(mean)
            self.history_scale.append(scale)
            values, masks = targets(selected)
            mean, scale = moments(values, masks)
            self.target_mean.append(mean)
            self.target_scale.append(scale)
        self.history_mean, self.history_scale = np.array(self.history_mean), np.array(self.history_scale)
        self.target_mean, self.target_scale = np.array(self.target_mean), np.array(self.target_scale)
        self.destination_mean = self.destination_scale = None
        if context:
            self.destination_mean, self.destination_scale = moments(
                np.array([r["destination"] for r in transfer_rows], dtype=float),
                np.array([r["destination_mask"] for r in transfer_rows]))
        self.fit_player_ids = [r["example_id"] for r in player_rows]
        self.fit_destination_ids = [r["example_id"] for r in transfer_rows] if context else []
        return self

    def features(self, rows):
        positions = position_indices(rows)
        length = self.history_length
        values = np.array([r["history"][-2 * length:] for r in rows], dtype=float)
        masks = np.array([r["history_mask"][-2 * length:] for r in rows])
        scaled = np.where(masks, (values - self.history_mean[positions]) / self.history_scale[positions], 0)
        sequence = np.concatenate((scaled.reshape(-1, length, 2), masks.reshape(-1, length, 2),
                                   np.array([r["roster_present"][-length:] for r in rows])[:, :, None],
                                   np.array([r["roster_verified"][-length:] for r in rows])[:, :, None],
                                   np.array([r["season_offsets"][-length:] for r in rows])[:, :, None]), axis=2)
        player = np.concatenate((sequence.reshape(len(rows), -1), np.eye(4)[positions]), axis=1)
        destination = np.empty((len(rows), 0))
        if self.context:
            values = np.array([r["destination"] for r in rows], dtype=float)
            observed = np.array([r["destination_mask"] for r in rows])
            scaled = np.where(observed, (values - self.destination_mean) / self.destination_scale, 0)
            destination = np.concatenate((scaled, observed), axis=1)
        return {"player": player.astype(np.float32), "sequence": sequence.astype(np.float32),
                "destination": destination.astype(np.float32), "positions": positions,
                "missing": ~masks.any(axis=1)}

    def scaled_targets(self, rows):
        values, masks = targets(rows)
        positions = position_indices(rows)
        return ((values - self.target_mean[positions]) / self.target_scale[positions]).astype(np.float32), masks

    def inverse(self, predictions, rows):
        positions = position_indices(rows)
        result = predictions * self.target_scale[positions] + self.target_mean[positions]
        result[:, 0] = np.maximum(result[:, 0], 0)
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite predictions")
        return result

    def metadata(self):
        metadata = {k: v.tolist() if isinstance(v, np.ndarray) else v
                    for k, v in vars(self).items() if not k.endswith("_ids")}
        for name in ("fit_player", "fit_destination"):
            ids = getattr(self, name + "_ids")
            metadata[name + "_count"] = len(ids)
            metadata[name + "_ids_sha256"] = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        return metadata


def tabular_features(preprocessor, rows):
    features = preprocessor.features(rows)
    return np.concatenate((features["player"], features["destination"]), axis=1)


def fit_tabular(family, config, preprocessor, rows, seed, iterations):
    x = tabular_features(preprocessor, rows)
    y, masks = preprocessor.scaled_targets(rows)
    models = []
    for target in range(2):
        model = (Ridge(**config) if family == "ridge" else
                 HistGradientBoostingRegressor(**config, max_iter=iterations, early_stopping=False,
                                               random_state=seed))
        model.fit(x[masks[:, target]], y[masks[:, target], target])
        models.append(model)
    return models


def predict_tabular(models, preprocessor, rows):
    x = tabular_features(preprocessor, rows)
    return preprocessor.inverse(np.column_stack([m.predict(x) for m in models]), rows)


def persistence(training, heldout):
    """Last observed value per target; no-history estimate is the training-position median."""
    medians = {}
    for position in POSITIONS:
        values, masks = targets([r for r in training if r["position"] == position])
        if np.any(masks.sum(axis=0) == 0):
            raise ValueError(f"No persistence training labels for {position}")
        medians[position] = [float(np.median(values[masks[:, j], j])) for j in range(2)]
    predictions = []
    for row in heldout:
        pair = []
        for target in range(2):
            observed = [row["history"][j] for j in range(target, 6, 2) if row["history_mask"][j]]
            pair.append(observed[-1] if observed else medians[row["position"]][target])
        predictions.append(pair)
    return np.array(predictions), medians


class Network(nn.Module):
    def __init__(self, player_size, destination_size, hidden_size, encoder="mlp", fusion_hidden_layers=1,
                 player_hidden_layers=2, sequence_size=7, output_size=2):
        super().__init__()
        if type(fusion_hidden_layers) is not int or fusion_hidden_layers < 1:
            raise ValueError("Fusion must contain a positive integer number of hidden layers")
        if type(player_hidden_layers) is not int or player_hidden_layers < 1:
            raise ValueError("Player encoder must contain a positive integer number of hidden layers")
        self.encoder_type = encoder
        self.output_size = output_size
        if encoder == "mlp":
            player_layers = [nn.Linear(player_size, hidden_size), nn.ReLU()]
            for _ in range(1, player_hidden_layers):
                player_layers.extend((nn.Linear(hidden_size, hidden_size), nn.ReLU()))
            self.player_encoder = nn.Sequential(*player_layers)
        elif encoder == "gru":
            self.player_encoder = nn.GRU(sequence_size, hidden_size, batch_first=True)
            self.position_encoder = nn.Linear(4, hidden_size)
        else:
            raise ValueError(f"Unsupported encoder: {encoder}")
        self.missing_history = nn.Parameter(torch.zeros(hidden_size))
        self.destination_encoder = (nn.Sequential(nn.Linear(destination_size, hidden_size), nn.ReLU())
                                    if destination_size else None)
        fusion_layers = [nn.Linear(hidden_size * (2 if destination_size else 1), hidden_size), nn.ReLU()]
        for _ in range(1, fusion_hidden_layers):
            fusion_layers.extend((nn.Linear(hidden_size, hidden_size), nn.ReLU()))
        self.fusion = nn.Sequential(*fusion_layers)
        self.heads = nn.Linear(hidden_size, 4 * output_size)

    def forward(self, features):
        if self.encoder_type == "mlp":
            player = self.player_encoder(features["player"])
        else:
            _, state = self.player_encoder(features["sequence"])
            player = state[-1] + self.position_encoder(features["player"][:, -4:])
        player = torch.where(features["missing"][:, None], self.missing_history[None, :], player)
        if self.destination_encoder is not None:
            player = torch.cat((player, self.destination_encoder(features["destination"])), dim=1)
        outputs = self.heads(self.fusion(player)).reshape(-1, 4, self.output_size)
        return outputs[torch.arange(len(outputs)), features["positions"]]


def tensor_features(preprocessor, rows):
    return {k: torch.from_numpy(v) for k, v in preprocessor.features(rows).items()}


def masked_huber(prediction, target, mask):
    if not mask.any():
        raise ValueError("Training batch has no observed targets")
    loss = nn.functional.huber_loss(prediction, target, reduction="none", delta=1.0)
    return loss[mask].mean()


def predict_network(model, preprocessor, rows):
    model.eval()
    with torch.no_grad():
        predictions = model(tensor_features(preprocessor, rows)).numpy()
    return preprocessor.inverse(predictions, rows)


def is_player_parameter(name):
    return name == "missing_history" or name.startswith(("player_encoder.", "position_encoder."))


def player_state(model):
    """Only the player representation crosses the same-school/transfer boundary."""
    return {name: value.detach().clone() for name, value in model.state_dict().items()
            if is_player_parameter(name)}


def network_optimizer(model, config):
    multiplier = config.get("encoder_learning_rate_multiplier", 1.0)
    if isinstance(multiplier, bool) or not isinstance(multiplier, (int, float)) or not 0 < multiplier <= 1:
        raise ValueError("Encoder learning-rate multiplier must be finite and in (0, 1]")
    parameters = model.parameters()
    if multiplier != 1:
        parameters = [{"params": [p for name, p in model.named_parameters() if is_player_parameter(name)],
                       "lr": config["learning_rate"] * multiplier, "name": "player"},
                      {"params": [p for name, p in model.named_parameters() if not is_player_parameter(name)],
                       "lr": config["learning_rate"], "name": "transfer"}]
    return torch.optim.AdamW(parameters, lr=config["learning_rate"], weight_decay=config["weight_decay"])


def train_network(config, preprocessor, training, seed, epochs, batch_size, parameter_cap,
                  validation=None, scales=None, patience=None, deadline=None, encoder="mlp",
                  initial_player_state=None):
    torch.manual_seed(seed)
    features = tensor_features(preprocessor, training)
    model = Network(features["player"].shape[1], features["destination"].shape[1], config["hidden_size"], encoder,
                    fusion_hidden_layers=config.get("fusion_hidden_layers", 1),
                    player_hidden_layers=config.get("player_hidden_layers", 2),
                    sequence_size=features["sequence"].shape[2])
    if initial_player_state is not None:
        expected = player_state(model)
        if set(initial_player_state) != set(expected):
            raise ValueError("Pretraining state must contain exactly the player encoder and missing-history representation")
        model.load_state_dict({**model.state_dict(), **initial_player_state})
    parameters = sum(p.numel() for p in model.parameters())
    if parameters > parameter_cap:
        raise ValueError(f"Model has {parameters} parameters; cap is {parameter_cap}")
    optimizer = network_optimizer(model, config)
    values, masks = preprocessor.scaled_targets(training)
    y, mask = torch.from_numpy(values), torch.from_numpy(masks)
    generator = torch.Generator().manual_seed(seed)
    curve, best_epoch, best_score = [], 0, math.inf
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        if deadline is not None and time.perf_counter() >= deadline:
            raise RuntimeError("Compute budget exhausted")
        model.train()
        order = torch.randperm(len(training), generator=generator)
        loss_sum, observed = 0.0, 0
        for indices in order.split(batch_size):
            optimizer.zero_grad()
            prediction = model({k: v[indices] for k, v in features.items()})
            batch_mask = mask[indices]
            loss = masked_huber(prediction, y[indices], batch_mask)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite neural loss")
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * int(batch_mask.sum())
            observed += int(batch_mask.sum())
        record = {"epoch": epoch, "masked_huber": loss_sum / observed}
        if validation is not None:
            score = metrics(validation, predict_network(model, preprocessor, validation), scales)["primary_score"]
            record["validation_score"] = score
            if score < best_score:
                best_epoch, best_score = epoch, score
        curve.append(record)
        if validation is not None and epoch - best_epoch >= patience:
            break
    return model, {"parameters": parameters, "epochs": len(curve), "best_epoch": best_epoch if validation else epochs,
                   "optimizer_steps": len(curve) * math.ceil(len(training) / batch_size),
                   "seconds": time.perf_counter() - started, "curve": curve,
                   "optimizer_learning_rates": {g.get("name", "all"): g["lr"] for g in optimizer.param_groups}}


def metrics(rows, predictions, scales):
    if predictions.shape != (len(rows), 2) or not np.isfinite(predictions).all():
        raise ValueError("Invalid prediction shape or values")
    values, masks = targets(rows)
    components = {}
    for position in POSITIONS:
        if position not in scales or not math.isfinite(scales[position]) or scales[position] <= 0:
            raise ValueError(f"Invalid evaluation scale: {position}")
        selected = np.array([r["position"] == position for r in rows])
        components[position] = {}
        for j, name in enumerate(("count", "yards")):
            eligible = selected & masks[:, j]
            if not eligible.any():
                raise ValueError(f"No evaluation labels: {position}/{name}")
            errors = predictions[eligible, j] - values[eligible, j]
            components[position][name] = {"n": int(eligible.sum()), "mae": float(np.abs(errors).mean()),
                                            "rmse": float(np.sqrt((errors ** 2).mean()))}
    score = sum(components[p]["yards"]["mae"] / scales[p] for p in POSITIONS) / 4
    return {"primary_score": score, "by_position": components}
