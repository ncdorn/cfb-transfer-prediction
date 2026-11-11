"""GRU fine-tuning hyperparameter search (pre-R5) under config/regular_season_rates_gru_tuning.json.

`run` refits the four rate-output GRU matrix variants over the frozen 12-candidate grid (the R3 grid, an
encoder learning-rate multiplier, multiplier plus stronger weight decay, and dropout), reusing the R3 GRU
pretraining checkpoints, then writes a deterministic report: per-candidate scores, the tuned selection against
the R3 selection with paired grouped intervals, and the pre-declared decision. Every R3-index refit must
reproduce R3 exactly. `verify` reloads every checkpoint and recomputes the report. R3's modules are imported
unchanged, so R3 and R4 still verify. 2025 is never touched.
"""

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch import nn

from phase2_models import Network, digest, is_player_parameter, network_optimizer, player_state
from rate_models import build_network, load_dataset, predict_rates, rate_metrics, rate_pair, supervised, weighted_huber
from run_rates import fold_data, neural_transforms, save_predictions, score, select, write_json
from run_rates_r4 import intervals, normalized, r3_predictions, seed_arrays, slice_score

HERE = Path(__file__)
SCRIPTS = [HERE] + [HERE.with_name(n) for n in ("run_rates.py", "rate_models.py", "phase2_models.py",
                                                 "run_rates_r4.py", "run_phase5.py")]
R3_SCRIPTS = ("run_rates.py", "rate_models.py", "phase2_models.py")
SUITE = {"gru_h3_player": ("rates_scratch", False), "gru_h3_destination": ("rates_scratch", True),
         "gru_pretrained_h3_player": ("rates_pretrained", False),
         "gru_pretrained_h3_destination": ("rates_pretrained", True)}
BASE_KEYS = ("hidden_size", "learning_rate", "weight_decay")
EXTRA_KEYS = ("encoder_learning_rate_multiplier", "dropout")


# ---------- network and training ----------

class DropoutNetwork(Network):
    """phase2 GRU Network with dropout on the player representation and the fusion output; no added parameters."""

    def __init__(self, *args, dropout, **keywords):
        super().__init__(*args, **keywords)
        if self.encoder_type != "gru":
            raise ValueError("Dropout candidates are GRU only")
        self.dropout = nn.Dropout(dropout)

    def forward(self, features):
        _, state = self.player_encoder(features["sequence"])
        player = state[-1] + self.position_encoder(features["player"][:, -4:])
        player = torch.where(features["missing"][:, None], self.missing_history[None, :], player)
        player = self.dropout(player)
        if self.destination_encoder is not None:
            player = torch.cat((player, self.destination_encoder(features["destination"])), dim=1)
        outputs = self.heads(self.dropout(self.fusion(player))).reshape(-1, 4, self.output_size)
        return outputs[torch.arange(len(outputs)), features["positions"]]


def tuned_network(settings, features, family):
    """rate_models.build_network unless the candidate declares dropout > 0."""
    if set(settings) - set(BASE_KEYS) - set(EXTRA_KEYS) or not set(BASE_KEYS) <= set(settings):
        raise ValueError(f"Unsupported candidate settings: {sorted(settings)}")
    dropout = settings.get("dropout", 0.0)
    if isinstance(dropout, bool) or not isinstance(dropout, (int, float)) or not 0 <= dropout < 1:
        raise ValueError("Dropout must be in [0, 1)")
    if dropout == 0:
        return build_network(settings, features, family)
    return DropoutNetwork(features["player"].shape[1], features["destination"].shape[1], settings["hidden_size"], family,
                          sequence_size=features["sequence"].shape[2], output_size=3, dropout=dropout)


def train(settings, pre, transform, training, seed, epochs, budget, target_weights, family="gru", validation=None,
          scales=None, patience=None, deadline=None, initial_player_state=None, delta=1.0):
    """rate_models.train for rate outputs, building the candidate's network; identical when dropout is absent."""
    rows = supervised(training)
    if not rows:
        raise ValueError("No supervised rows")
    torch.manual_seed(seed)
    features = {k: torch.from_numpy(v) for k, v in pre.features(rows).items()}
    model = tuned_network(settings, features, family)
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
            rates, games = predict_rates(model, pre, transform, validation)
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


def neural_fit(ctx, variant, kind, context, index, settings, year, seed, sources=None):
    """run_rates.neural_fit (rates only) with the candidate's settings and network."""
    config, budget, fold = ctx["config"], ctx["budget"], ctx["folds"][year]
    part, weights, delta = fold["part"], config["loss"]["target_weights"], config["loss"]["delta"]
    history = config["neural"]["matrix_history_length"]
    inner_pre, inner_transform = neural_transforms(ctx, year, True, history, context, "rates")
    pre, transform = neural_transforms(ctx, year, False, history, context, "rates")
    inner_state, outer_state = (sources["inner"][0], sources["outer"][0]) if sources else (None, None)
    _, inner_log = train(settings, inner_pre, inner_transform, part["internal_transfer_train"], seed,
                         budget["max_transfer_epochs"], budget, weights, "gru", part["internal_transfer_validation"],
                         fold["scales"]["all_accepted"]["inner"], config["early_stopping_patience"], ctx["deadline"],
                         inner_state, delta)
    duration = inner_log["best_epoch"]
    model, outer_log = train(settings, pre, transform, part["transfer_train"], seed, duration, budget, weights, "gru",
                             deadline=ctx["deadline"], initial_player_state=outer_state, delta=delta)
    heldout = part["heldout"]
    rates, games = predict_rates(model, pre, transform, heldout)
    path = ctx["checkpoints"] / f"{variant}_c{index}_{year}_s{seed}.pt"
    torch.save({"state_dict": model.state_dict(), "settings": settings, "family": "gru", "kind": kind,
                "history": history, "context": context, "duration": duration,
                "preprocessing": pre.metadata(), "targets": transform.metadata()}, path)
    save_predictions(ctx["stream"], variant, index, seed, year, heldout, rates, games)
    log = {"variant": variant, "kind": kind, "family": "gru", "history": history, "context": context,
           "configuration_index": index, "settings": settings, "year": year, "seed": seed, "seed_invariant": False,
           "duration": duration, "inner_training": inner_log, "outer_training": outer_log,
           "metrics": score(heldout, rates, games, fold["scales"]), "checkpoint": str(path),
           "checkpoint_sha256": digest(path)}
    if sources:
        log.update(inner_pretraining_checkpoint_sha256=sources["inner"][1]["checkpoint_sha256"],
                   pretraining_checkpoint_sha256=sources["outer"][1]["checkpoint_sha256"])
    return log, rates, games


# ---------- inputs and plan ----------

def validate_candidates(config, dev):
    """The grid starts with the R3 GRU grid; later candidates keep their base width and learning rate."""
    candidates, r3_grid = config["grid"]["candidates"], dev["neural"]["gru"]
    if not 3 < len(candidates) <= config["grid"]["configuration_cap"]:
        raise ValueError("Candidate count must exceed the R3 grid and respect the declared cap")
    seen = []
    for index, candidate in enumerate(candidates):
        settings, base = candidate["settings"], candidate["base"]
        if set(candidate) != {"base", "name", "settings"} or not 0 <= base < len(r3_grid):
            raise ValueError(f"Candidate {index}: malformed")
        if set(settings) - set(BASE_KEYS) - set(EXTRA_KEYS) or not set(BASE_KEYS) <= set(settings):
            raise ValueError(f"Candidate {index}: unsupported settings keys")
        if index < len(r3_grid) and (base != index or settings != r3_grid[index]):
            raise ValueError("Candidates must start with the R3 GRU grid in order")
        if any(settings[k] != r3_grid[base][k] for k in ("hidden_size", "learning_rate")):
            raise ValueError(f"Candidate {index}: width and base learning rate must equal its base")
        for key, low, high in (("encoder_learning_rate_multiplier", 0, 1), ("dropout", 0, 1)):
            if key in settings:  # declared values must change the base: no explicit defaults
                value = settings[key]
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not low < value < high:
                    raise ValueError(f"Candidate {index}: {key} must be strictly between {low} and {high}")
        if settings in seen:
            raise ValueError(f"Candidate {index}: duplicate settings")
        seen.append(settings)
    return candidates


def load_inputs(config_path):
    config = json.loads(config_path.read_text())
    if config["status"] != "frozen":
        raise ValueError("Freeze the GRU tuning contract before running")
    dev = json.loads(Path(config["development_config"]).read_text())
    budget = json.loads(Path(config["compute"]["budget_contract"]).read_text())["compute_budget"]
    manifest, rows = load_dataset(dev["dataset_dir"], dev["dataset_version"])
    r3_path = Path(config["development_run"])
    r3 = json.loads(r3_path.read_text())
    verification = json.loads(Path(config["development_verification"]).read_text())
    current = {str(p): digest(p) for p in SCRIPTS if p.name in R3_SCRIPTS}
    pins = ((r3_path, config["development_run_sha256"]),
            (r3_path.parent / "predictions.jsonl", config["development_predictions_sha256"]),
            (Path(config["r4_report"]), config["r4_report_sha256"]), (Path(config["prior_run"]), config["prior_run_sha256"]))
    if any(digest(path) != pinned for path, pinned in pins):
        raise ValueError("A pinned R3, R4 or prior-run file changed")
    if (r3["status"] != "complete" or verification["run_sha256"] != digest(r3_path)
            or not verification["predictions_masks_scores_reproduced"] or r3["scripts"] != current
            or r3["flat_sha256"] != manifest["outputs"]["flat.jsonl"]["sha256"] or r3["config"] != dev
            or r3["test_2025_evaluated"] or digest(config["development_pilot"]) != r3["pilot_sha256"]):
        raise ValueError("Requires the verified, complete R3 run with unchanged code, config and data")
    prior = json.loads(Path(config["prior_run"]).read_text())
    if prior["status"] != "complete" or prior.get("test_2025_evaluated"):
        raise ValueError("Prior run must be complete and must not have evaluated 2025")
    if config["development_years"] != dev["development_years"] or config["seeds"] != dev["seeds"]:
        raise ValueError("Years and seeds must match R3")
    if config["variants"] != list(SUITE) or any(v not in r3["selected"] for v in SUITE):
        raise ValueError("Variants must be the four R3 GRU matrix variants")
    validate_candidates(config, dev)
    return config, dev, budget, manifest, rows, r3, prior


def r3_encoders(r3, dev):
    """R3 GRU encoder states keyed (base index, year, stage, seed), hash-checked against the R3 run."""
    encoders = {}
    for item in r3["pretraining"]:
        if item["family"] != "gru":
            continue
        path = Path(item["checkpoint"])
        if digest(path) != item["checkpoint_sha256"]:
            raise ValueError(f"R3 pretraining checkpoint changed: {path}")
        saved = torch.load(path, weights_only=True)
        if saved["family"] != "gru" or saved["settings"] != dev["neural"]["gru"][item["configuration_index"]]:
            raise ValueError(f"{path}: not an R3 GRU encoder for its configuration")
        state = {k: v for k, v in saved["state_dict"].items() if is_player_parameter(k)}
        key = (item["configuration_index"], item["year"], "inner" if item["internal"] else "outer", item["seed"])
        if key in encoders:
            raise ValueError(f"Duplicate R3 encoder {key}")
        encoders[key] = (state, item)
    expected = len(dev["neural"]["gru"]) * len(dev["development_years"]) * 2 * len(dev["seeds"])
    if len(encoders) != expected:
        raise ValueError(f"Expected {expected} R3 GRU encoders, found {len(encoders)}")
    return encoders


def estimate_hours(config, dev, budget, folds, pilot):
    """2x (inner plus outer transfer step ceilings x pilot seconds per step) over the whole suite and grid."""
    timed = {(m["kind"], m["family"], m["context"]): m["seconds_per_step"] for m in pilot["measurements"]}
    seconds = 0.0
    for kind, context in SUITE.values():
        for year in dev["development_years"]:
            part = folds[year]["part"]
            steps = sum(math.ceil(len(supervised(part[n])) / budget["batch_size"])
                        for n in ("internal_transfer_train", "transfer_train"))
            seconds += len(dev["seeds"]) * steps * budget["max_transfer_epochs"] * timed[("rates_scratch", "gru", context)]
    return 2 * len(config["grid"]["candidates"]) * seconds / 3600


def all_fits(ctx, config, dev, log, account, r3_groups):
    """Every fit in suite, candidate, year, seed order; R3-index refits must equal R3 predictions."""
    for variant, (kind, context) in SUITE.items():
        for index, candidate in enumerate(config["grid"]["candidates"]):
            for year in dev["development_years"]:
                heldout = ctx["folds"][year]["part"]["heldout"]
                for seed in dev["seeds"]:
                    sources = None
                    if kind == "rates_pretrained":
                        sources = {stage: ctx["encoders"][(candidate["base"], year, stage, seed)]
                                   for stage in ("inner", "outer")}
                    fit, rates, games = neural_fit(ctx, variant, kind, context, index, candidate["settings"], year,
                                                   seed, sources)
                    if index < len(dev["neural"]["gru"]):
                        records = r3_groups[(variant, index, year)][seed]
                        if ([r["example_id"] for r in records] != [r["example_id"] for r in heldout]
                                or not np.array_equal(rates, [r["rates"] for r in records])
                                or not np.array_equal(games, [r["games"] for r in records])):
                            raise ValueError(f"{variant} c{index} {year} s{seed}: refit does not reproduce R3")
                    log(fit)
            account("running")


# ---------- report ----------

def report(config, dev, folds, r3, groups, fits):
    years, bootstrap = dev["development_years"], {"repetitions": 1000, "groupings": ["athlete", "destination"]}
    candidates, r3_count = config["grid"]["candidates"], len(dev["neural"]["gru"])
    cohorts = {y: [r for r in folds[y]["part"]["heldout"] if rate_pair(r)] for y in years}
    scales = {y: folds[y]["scales"]["all_accepted"]["outer"] for y in years}
    full = {y: {"rows": cohorts[y]} for y in years}
    selected = select(fits, dev)
    errors = {v: {i: {y: normalized(cohorts[y], seed_arrays(groups, v, i, y, cohorts[y]), scales[y]) for y in years}
                  for i in range(len(candidates))} for v in SUITE}
    variants, decisions = {}, {}
    for v in SUITE:
        chosen = selected[v]
        for c in chosen["candidates"]:
            for y in years:
                rebuilt = slice_score(cohorts[y], errors[v][c["configuration_index"]][y])
                if not math.isclose(rebuilt, c["by_year"][str(y)]["mean_score"], rel_tol=1e-12):
                    raise ValueError(f"{v} c{c['configuration_index']} {y}: row errors do not reproduce fit scores")
        r3_choice = r3["selected"][v]
        r3_candidates = [c["selection_score"] for c in r3_choice["candidates"]]
        if [c["selection_score"] for c in chosen["candidates"][:r3_count]] != r3_candidates:
            raise ValueError(f"{v}: R3-index candidate scores differ from R3")
        reference, tuned = r3_choice["configuration_index"], chosen["configuration_index"]
        by_year = {str(y): chosen["by_year"][str(y)]["mean_score"] - r3_choice["by_year"][str(y)]["mean_score"]
                   for y in years}
        comparison = {"r3_index": reference, "tuned_index": tuned, "tuned_name": candidates[tuned]["name"],
                      "r3_selection_score": r3_choice["selection_score"], "tuned_selection_score": chosen["selection_score"],
                      "difference": chosen["selection_score"] - r3_choice["selection_score"], "by_year": by_year,
                      "sensitivity_difference": chosen["sensitivity_selection_score"]
                      - r3_choice["sensitivity_selection_score"], "intervals": None}
        if tuned != reference:
            rowwise = {i: {y: errors[v][i][y].mean(axis=1) for y in years} for i in (reference, tuned)}
            comparison["intervals"] = intervals(full, rowwise[reference], rowwise[tuned], bootstrap)
        adopt = (tuned >= r3_count and comparison["difference"] < 0 and all(d < 0 for d in by_year.values())
                 and all(comparison["intervals"][g]["interval_95_percentile"][1] < 0 for g in bootstrap["groupings"]))
        decisions[v] = {"adopted": adopt, "configuration_index": tuned if adopt else reference}
        modifications = {}
        for i, c in enumerate(candidates[r3_count:], r3_count):
            a, b = chosen["candidates"][i], chosen["candidates"][c["base"]]
            modifications[f"c{i}_{c['name']}_minus_c{c['base']}"] = {
                "difference": a["selection_score"] - b["selection_score"],
                "by_year": {str(y): a["by_year"][str(y)]["mean_score"] - b["by_year"][str(y)]["mean_score"] for y in years}}
        variants[v] = {"comparison": comparison, "modifications": modifications,
                       "candidates": [{"configuration_index": c["configuration_index"],
                                       "name": candidates[c["configuration_index"]]["name"], "settings": c["settings"],
                                       "selection_score": c["selection_score"],
                                       "sensitivity_selection_score": c["sensitivity_selection_score"],
                                       "by_year": {y: {k: c["by_year"][y][k] for k in
                                                       ("mean_score", "seed_score_std_ddof0", "durations", "games_mae")}
                                                   for y in c["by_year"]},
                                       "one_epoch_durations": sum(d == 1 for y in c["by_year"]
                                                                  for d in c["by_year"][y]["durations"])}
                                      for c in chosen["candidates"]],
                       "tuned_raw_by_position": {y: chosen["by_year"][y]["by_position"] for y in chosen["by_year"]},
                       "r3_raw_by_position": {y: r3_choice["by_year"][y]["by_position"] for y in r3_choice["by_year"]}}
    matched = {}
    for context in ("player", "destination"):
        scratch, pretrained = selected[f"gru_h3_{context}"], selected[f"gru_pretrained_h3_{context}"]
        for a, b in zip(pretrained["candidates"], scratch["candidates"]):
            matched[f"gru_pretrained_h3_{context}_minus_gru_h3_{context}_c{a['configuration_index']}"] = {
                "difference": a["selection_score"] - b["selection_score"],
                "by_year": {y: a["by_year"][y]["mean_score"] - b["by_year"][y]["mean_score"] for y in a["by_year"]}}
    r4 = json.loads(Path(config["r4_report"]).read_text())["selection_record"]
    suite_scores = {v: s["selection_score"] for v, s in r4["variants"].items() if "_totals_" not in v}
    adopted = [v for v, d in decisions.items() if d["adopted"]]
    for v in adopted:
        suite_scores[v] = variants[v]["comparison"]["tuned_selection_score"]
    others = min(s for v, s in suite_scores.items() if v not in adopted)
    winners = [v for v in adopted if suite_scores[v] < others]  # exact ties keep the R4 champion
    champion = min(winners, key=suite_scores.get) if winners else r4["champion"]
    counts = {f: len(dev["tabular"][f]) for f in ("ridge", "boosted_tree")}
    counts.update(mlp=len(dev["neural"]["mlp"]), gru_r3=r3_count, gru_this_round=len(candidates))
    return {"contract_version": config["contract_version"], "test_2025_evaluated": False, "variants": variants,
            "matched_pretrained_minus_scratch": matched, "decisions": decisions, "candidate_counts": counts,
            "champion": {"r4": r4["champion"], "after_decision": champion,
                         "score": suite_scores[champion]}}


# ---------- modes ----------

def provenance(config_path, config):
    return {"config_sha256": digest(config_path), "development_run_sha256": digest(config["development_run"]),
            "prior_run_sha256": digest(config["prior_run"]), "scripts": {str(p): digest(p) for p in SCRIPTS}}


def contexts(manifest, rows, dev):
    minimum = manifest["config"]["scale_min_training_rate_pairs"]
    return {"config": dev, "minimum": minimum, "transforms": {},
            "folds": {y: fold_data(manifest, rows, y, minimum) for y in dev["development_years"]}}


def run(args):
    config, dev, budget, manifest, rows, r3, prior = load_inputs(args.config)
    consumed = prior["cumulative_development_hours"]
    if args.prior_failed_run is not None:
        failed = json.loads(args.prior_failed_run.read_text())
        if (failed["status"] != "failed" or failed["config_sha256"] != digest(args.config)
                or failed["cumulative_development_hours"] < consumed):
            raise ValueError("Prior failed run must use this contract and account for the prior run")
        consumed = failed["cumulative_development_hours"]
    remaining = budget["development_device_hours"] - consumed
    if args.output_dir.exists():
        raise FileExistsError(f"Use a new output directory to preserve previous runs: {args.output_dir}")
    torch.set_num_threads(dev["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    ctx = {**contexts(manifest, rows, dev), "budget": budget, "deadline": started + remaining * 3600,
           "checkpoints": args.output_dir / "checkpoints", "encoders": r3_encoders(r3, dev)}
    estimate = estimate_hours(config, dev, budget, ctx["folds"], json.loads(Path(config["development_pilot"]).read_text()))
    if estimate > remaining:
        raise RuntimeError(f"Estimate {estimate:.3f} h exceeds the remaining {remaining:.3f} h")
    r3_groups = r3_predictions(Path(config["development_run"]).parent)
    ctx["checkpoints"].mkdir(parents=True)
    result = {"created_at": datetime.now(timezone.utc).isoformat(), **provenance(args.config, config), "config": config,
              "status": "running", "prior_development_hours": consumed,
              "prior_failed_run_sha256": digest(args.prior_failed_run) if args.prior_failed_run else None,
              "estimated_hours_with_2x_margin": estimate, "fits": [], "test_2025_evaluated": False}

    def account(status):
        result["status"] = status
        result["elapsed_seconds"] = time.perf_counter() - started
        result["development_device_hours"] = result["elapsed_seconds"] / 3600
        result["cumulative_development_hours"] = consumed + result["development_device_hours"]
        write_json(args.output_dir / "run.json", result)
        if result["cumulative_development_hours"] > budget["development_device_hours"]:
            raise RuntimeError("Development compute budget exhausted")

    def log(fit):
        result["fits"].append(fit)
        print(f"{fit['variant']} c{fit['configuration_index']} {fit['year']} s{fit['seed']}: "
              f"S={fit['metrics']['primary_rate_score']:.4f} duration={fit['duration']}", flush=True)

    try:
        account("running")
        with (args.output_dir / "predictions.jsonl").open("w") as ctx["stream"]:
            all_fits(ctx, config, dev, log, account, r3_groups)
        result["predictions_sha256"] = digest(args.output_dir / "predictions.jsonl")
        account("analyzing")
        analysis = report(config, dev, ctx["folds"], r3, r3_predictions(args.output_dir), result["fits"])
        write_json(args.output_dir / "report.json", analysis)
        result["report_sha256"] = digest(args.output_dir / "report.json")
        write_summary(args.output_dir / "summary.md", analysis)
        account("analyzing")
    except BaseException:
        result["status"] = "failed"
        result["elapsed_seconds"] = time.perf_counter() - started
        result["development_device_hours"] = result["elapsed_seconds"] / 3600
        result["cumulative_development_hours"] = consumed + result["development_device_hours"]
        write_json(args.output_dir / "run.json", result)
        raise
    account("complete")  # the budget was checked by the last account("analyzing")
    print(f"GRU tuning complete: {result['development_device_hours']:.3f} CPU hours; cumulative "
          f"{result['cumulative_development_hours']:.3f}", flush=True)


def run_verify(args):
    config, dev, budget, manifest, rows, r3, prior = load_inputs(args.config)
    run_path = args.output_dir / "run.json"
    result = json.loads(run_path.read_text())
    if (result["status"] != "complete" or any(result[k] != v for k, v in provenance(args.config, config).items())
            or result["config"] != config):
        raise ValueError("Run is incomplete or its contract, inputs or code changed")
    if digest(args.output_dir / "predictions.jsonl") != result["predictions_sha256"]:
        raise ValueError("Predictions changed")
    torch.set_num_threads(dev["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    ctx = contexts(manifest, rows, dev)
    groups = r3_predictions(args.output_dir)
    candidates = config["grid"]["candidates"]
    expected = len(SUITE) * len(candidates) * len(dev["development_years"]) * len(dev["seeds"])
    if len(result["fits"]) != expected or len(groups) != expected // len(dev["seeds"]):
        raise ValueError("Fit or prediction counts differ from the suite")
    r3_groups = r3_predictions(Path(config["development_run"]).parent)
    linked = {item["checkpoint_sha256"]: (item["configuration_index"], item["year"], item["internal"], item["seed"])
              for item in r3["pretraining"] if item["family"] == "gru"}
    for fit in result["fits"]:
        year, fold = fit["year"], ctx["folds"][fit["year"]]
        heldout = fold["part"]["heldout"]
        records = groups[(fit["variant"], fit["configuration_index"], year)][fit["seed"]]
        if digest(fit["checkpoint"]) != fit["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint changed: {fit['checkpoint']}")
        saved = torch.load(fit["checkpoint"], weights_only=True)
        if (saved["settings"] != candidates[fit["configuration_index"]]["settings"] or saved["duration"] != fit["duration"]
                or (saved["kind"], saved["context"]) != SUITE[fit["variant"]] or fit["kind"] != saved["kind"]):
            raise ValueError(f"{fit['checkpoint']}: settings, duration or variant differ")
        pre, transform = neural_transforms(ctx, year, False, saved["history"], saved["context"], "rates")
        if saved["preprocessing"] != pre.metadata() or saved["targets"] != transform.metadata():
            raise ValueError(f"{fit['checkpoint']}: transforms differ from a deterministic refit")
        model = tuned_network(saved["settings"], {k: torch.from_numpy(v) for k, v in pre.features(heldout[:1]).items()},
                              "gru")
        model.load_state_dict(saved["state_dict"])
        rates, games = predict_rates(model, pre, transform, heldout)
        if ([r["example_id"] for r in records] != [r["example_id"] for r in heldout]
                or not np.array_equal(rates, [r["rates"] for r in records])
                or not np.array_equal(games, [r["games"] for r in records])
                or score(heldout, rates, games, fold["scales"]) != fit["metrics"]):
            raise ValueError(f"{fit['variant']} c{fit['configuration_index']} {year} s{fit['seed']}: predictions differ")
        if fit["configuration_index"] < len(dev["neural"]["gru"]) and not (
                np.array_equal(rates, [r["rates"] for r in r3_groups[(fit["variant"], fit["configuration_index"], year)][fit["seed"]]])
                and np.array_equal(games, [r["games"] for r in r3_groups[(fit["variant"], fit["configuration_index"], year)][fit["seed"]]])):
            raise ValueError(f"{fit['checkpoint']}: R3-index refit does not reproduce R3")
        if fit["kind"] == "rates_pretrained":
            base = candidates[fit["configuration_index"]]["base"]
            if (linked.get(fit["inner_pretraining_checkpoint_sha256"]) != (base, year, True, fit["seed"])
                    or linked.get(fit["pretraining_checkpoint_sha256"]) != (base, year, False, fit["seed"])):
                raise ValueError(f"{fit['checkpoint']}: does not link to its R3 base encoder")
    r3_encoders(r3, dev)
    analysis = report(config, dev, ctx["folds"], r3, groups, result["fits"])
    if (json.loads(json.dumps(analysis)) != json.loads((args.output_dir / "report.json").read_text())
            or digest(args.output_dir / "report.json") != result["report_sha256"]):
        raise ValueError("Recomputed report differs")
    write_json(args.output_dir / "verification.json", {
        "created_at": datetime.now(timezone.utc).isoformat(), "run_sha256": digest(run_path),
        "report_sha256": result["report_sha256"], "fits_verified": len(result["fits"]), "report_reproduced": True,
        "elapsed_seconds": time.perf_counter() - started, "test_2025_evaluated": False})
    print(f"Verified {len(result['fits'])} fits and the report", flush=True)


def write_summary(path, analysis):
    lines = ["# GRU fine-tuning search", "", "S on the frozen R3 held-out cohort (lower is better). 2025 was not evaluated.",
             "", "| Variant | R3 | Tuned | Difference | 2023 / 2024 | Athlete 95% | Destination 95% | Adopted |",
             "| --- | ---: | ---: | ---: | --- | --- | --- | --- |"]
    for v, item in analysis["variants"].items():
        c = item["comparison"]
        a, d = ((f"[{x[0]:+.4f}, {x[1]:+.4f}]" for x in (c["intervals"][g]["interval_95_percentile"]
                                                         for g in ("athlete", "destination")))
                if c["intervals"] else ("-", "-"))
        years = " / ".join(f"{x:+.4f}" for x in c["by_year"].values())
        lines.append(f"| {v} | c{c['r3_index']} {c['r3_selection_score']:.4f} | c{c['tuned_index']} "
                     f"{c['tuned_selection_score']:.4f} | {c['difference']:+.4f} | {years} | {a} | {d} | "
                     f"{analysis['decisions'][v]['adopted']} |")
    lines += ["", "| Variant | " + " | ".join(f"c{i}" for i in range(len(next(iter(analysis['variants'].values()))['candidates'])))
              + " |", "| --- |" + " ---: |" * len(next(iter(analysis['variants'].values()))['candidates'])]
    for v, item in analysis["variants"].items():
        lines.append(f"| {v} | " + " | ".join(f"{c['selection_score']:.4f}" for c in item["candidates"]) + " |")
    lines += ["", f"Champion: {json.dumps(analysis['champion'])}", f"Candidate counts: {json.dumps(analysis['candidate_counts'])}"]
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "verify"))
    parser.add_argument("--config", type=Path, default=Path("config/regular_season_rates_gru_tuning.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/regular_season_rates/rates_v2/gru_tuning"))
    parser.add_argument("--prior-failed-run", type=Path, help="Failed run whose compute carries forward")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        (run if args.mode == "run" else run_verify)(args)


if __name__ == "__main__":
    main()
