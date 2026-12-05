"""Training-only augmentation of the frozen five-field historical input schema."""

from unittest.mock import patch

import torch

import run_rates_gru_tuning as tuning
from phase2_models import Network
from rate_models import supervised


ORIGINAL_TRAIN = tuning.train
POLICIES = ("none", "truncate", "noise", "pretraining_views")
TRUNCATION_PROBABILITY = 0.25
LOG_NOISE_SD = 0.05


def augment(features, mean, scale, policy):
    """Preserve calendars, roster flags, GP and labels; modify only training history statistics."""
    if policy not in POLICIES:
        raise ValueError(f"Unknown augmentation policy: {policy}")
    if policy == "none":
        return features
    sequence = features["sequence"].clone()
    if sequence.shape[1:] != (3, 13):
        raise ValueError("Augmentation requires the frozen three-season five-field schema")
    n = len(sequence)
    active = torch.ones(n, dtype=torch.bool)
    if policy == "pretraining_views":
        active = torch.rand(n) < 0.5
    if policy in ("noise", "pretraining_views"):
        factors = torch.exp(torch.randn(n, 3, 1) * LOG_NOISE_SD - LOG_NOISE_SD ** 2 / 2)
        factors = torch.where(active[:, None, None], factors, torch.ones_like(factors))
        means, scales = mean[features["positions"]], scale[features["positions"]]
        for field in (0, 1, 3, 4):  # count, yards and their rates share one factor; GP is untouched
            raw = sequence[:, :, field] * scales[:, :, field] + means[:, :, field]
            noisy = (raw * factors[:, :, 0] - means[:, :, field]) / scales[:, :, field]
            observed = sequence[:, :, field + 5].bool()
            sequence[:, :, field] = torch.where(observed & active[:, None], noisy, sequence[:, :, field])
    if policy in ("truncate", "pretraining_views"):
        truncate = (torch.rand(n) < TRUNCATION_PROBABILITY) & active
        retained = torch.randint(1, 3, (n,))  # retain most recent one or two calendar slots
        dropped = (torch.arange(3)[None, :] < (3 - retained)[:, None]) & truncate[:, None]
        sequence[:, :, :10] = torch.where(dropped[:, :, None], 0.0, sequence[:, :, :10])
    player = torch.cat((sequence.reshape(n, -1), features["player"][:, -4:]), dim=1)
    return {**features, "sequence": sequence, "player": player,
            "missing": ~sequence[:, :, 5:10].bool().any(dim=(1, 2))}


class AugmentedNetwork(Network):
    """No additional parameters or state keys; evaluation is the unchanged base forward path."""

    def __init__(self, settings, features, pre, policy):
        super().__init__(features["player"].shape[1], features["destination"].shape[1], settings["hidden_size"],
                         "gru", sequence_size=features["sequence"].shape[2], output_size=3)
        self.augmentation_policy = policy
        self.history_mean = torch.tensor(pre.mean.reshape(4, 3, 5), dtype=torch.float32)
        self.history_scale = torch.tensor(pre.scale.reshape(4, 3, 5), dtype=torch.float32)

    def forward(self, features):
        if self.training:
            features = augment(features, self.history_mean, self.history_scale, self.augmentation_policy)
        return super().forward(features)


def train(settings, pre, transform, training, *args, policy="none", **kwargs):
    """Reuse the unchanged tuned trainer, with a training-only network input transform."""
    if policy not in POLICIES:
        raise ValueError(f"Unknown augmentation policy: {policy}")
    unique_rows, unique_supervised = len(training), len(supervised(training))
    if policy == "pretraining_views":
        # Two exposures per example per epoch; a stochastic half use augmented inputs.
        training = training + training

    def network(candidate, features, family):
        if family != "gru" or candidate.get("dropout", 0):
            raise ValueError("This experiment supports only the fixed GRU without dropout")
        return AugmentedNetwork(candidate, features, pre, policy)

    if policy == "none":
        model, log = ORIGINAL_TRAIN(settings, pre, transform, training, *args, **kwargs)
    else:
        with patch.object(tuning, "tuned_network", network):
            model, log = ORIGINAL_TRAIN(settings, pre, transform, training, *args, **kwargs)
    log.update(augmentation_policy=policy, unique_training_rows=unique_rows,
               unique_supervised_rows=unique_supervised)
    return model, log
