"""Audited ESPN prior full-season games and matching production rates for development."""

import argparse
import hashlib
import json
import math
import re
import subprocess
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import numpy as np

from phase2_models import POSITIONS, Preprocessor, digest, load_dataset, moments, position_indices
from run_phase2 import write_json


ESPN_ROOT = "https://sports.core.api.espn.com/v2/sports/football/leagues/college-football/seasons"
FIELDS = {"QB": ("passingAttempts", "passingYards"), "RB": ("rushingAttempts", "rushingYards"),
          "WR": ("receptions", "receivingYards"), "TE": ("receptions", "receivingYards")}


def source_rows(dataset_dir):
    manifest, indexed = load_dataset(dataset_dir)
    path = dataset_dir / "source.jsonl"
    if digest(path) != manifest["outputs"]["source.jsonl"]["sha256"]:
        raise ValueError("Frozen source-table hash mismatch")
    rows = []
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["outcome_year"] < 2025 and row["cohort"] == "transfer":
                if row["example_id"] not in indexed:
                    raise ValueError("Source example absent from the frozen dataset")
                rows.append(row)
    return manifest, indexed, rows


def requests_for(rows):
    requests = set()
    for row in rows:
        for history in row["history"]:
            if history["roster_verified"] and any(history["observed_mask"]):
                if history["year"] >= row["outcome_year"] or history["year"] >= 2024:
                    raise ValueError("Exposure source violates the development history boundary")
                requests.add((history["year"], row["player_id"]))
    return sorted(requests)


def source_url(year, player_id):
    if not re.fullmatch(r"\d+", str(player_id)) or not 2018 <= year <= 2024:
        raise ValueError("Expected a numeric athlete ID and a development season")
    return f"{ESPN_ROOT}/{year}/types/3/athletes/{player_id}/statistics/0"


def fetch(dataset_dir, raw_dir, max_requests, workers=4, transport="urllib"):
    _, _, rows = source_rows(dataset_dir)
    pending = [(year, player) for year, player in requests_for(rows) if not (raw_dir / f"{year}_{player}.json").exists()]
    if len(pending) > max_requests:
        raise ValueError(f"Need {len(pending)} uncached ESPN requests; declared limit is {max_requests}")
    if workers not in range(1, 9):
        raise ValueError("Use between one and eight ESPN workers")
    if transport not in ("urllib", "curl"):
        raise ValueError("Unknown source transport")
    raw_dir.mkdir(parents=True, exist_ok=True)

    def retrieve(item):
        year, player = item
        url = source_url(year, player)
        status, record = 200, None
        try:
            if transport == "curl":
                response = subprocess.run(["curl", "--silent", "--show-error", "--max-time", "45",
                                           "--write-out", "\n%{http_code}", url], check=True, capture_output=True)
                body, status_text = response.stdout.rsplit(b"\n", 1)
                status = int(status_text)
                if status == 200:
                    record = json.loads(body)
                elif status not in (204, 404):
                    raise RuntimeError(f"ESPN {year}/{player} returned HTTP {status}; stopped without retry")
            else:
                with urlopen(url, timeout=45) as response:
                    status = response.status
                    if status == 200:
                        record = json.load(response)
                    elif status != 204:
                        raise RuntimeError(f"Unexpected ESPN response status: {status}")
        except HTTPError as error:
            # A missing athlete-season is recorded as unknown, never a zero appearance count.
            if error.code not in (404, 204):
                raise RuntimeError(f"ESPN athlete-season returned HTTP {error.code}; stopped without retry") from error
            status = error.code
        except (URLError, TimeoutError) as error:
            raise RuntimeError(f"ESPN {year}/{player} request failed; cached records preserved: {error}") from error
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f"ESPN {year}/{player} curl failed: {error.stderr.decode().strip()}") from error
        payload = {"url": url, "retrieved_at": datetime.now(timezone.utc).isoformat(),
                   "http_status": status, "record": record, "transport": transport}
        write_json(raw_dir / f"{year}_{player}.json", payload)
        time.sleep(0.1)

    completed, queue = 0, iter(pending)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        active = {pool.submit(retrieve, item) for item in [next(queue, None) for _ in range(workers)] if item is not None}
        while active:
            done, active = wait(active, return_when=FIRST_COMPLETED)
            # Inspect the entire completed batch before submitting anything else; failures stop the batch.
            for future in done:
                future.result()
            completed += len(done)
            if completed % 25 < len(done) or completed == len(pending):
                print(f"Exposure sources: {completed}/{len(pending)} new snapshots saved", flush=True)
            for _ in done:
                item = next(queue, None)
                if item is not None:
                    active.add(pool.submit(retrieve, item))


def parse_record(snapshot, year, player_id, position):
    if snapshot["url"] != source_url(year, player_id):
        raise ValueError("Exposure snapshot URL mismatch")
    if datetime.fromisoformat(snapshot["retrieved_at"]).tzinfo is None:
        raise ValueError("Exposure retrieval time lacks timezone")
    if snapshot["http_status"] in (404, 204):
        return [None] * 3, "source_unavailable"
    if snapshot["http_status"] != 200:
        raise ValueError("Unsuccessful exposure snapshot")
    record = snapshot["record"]
    if f"/seasons/{year}" not in record["season"]["$ref"] or f"/athletes/{player_id}" not in record["athlete"]["$ref"]:
        raise ValueError("Exposure athlete/season reference mismatch")
    if f"/seasons/{year}/types/3" not in record["seasonType"]["$ref"]:
        raise ValueError("Exposure source is not the declared cumulative season type")
    stats = {}
    for category in record["splits"]["categories"]:
        for stat in category["stats"]:
            key = (category["name"], stat["name"])
            if key in stats:
                raise ValueError("Duplicate exposure statistic")
            value = stat.get("value")
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)):
                raise ValueError("Invalid numeric exposure statistic")
            stats[key] = value
    games = stats.get(("general", "gamesPlayed"))
    category = "passing" if position == "QB" else "rushing" if position == "RB" else "receiving"
    count, yards = (stats.get((category, name)) for name in FIELDS[position])
    if games is None:
        return [None] * 3, "unknown_games"
    if games < 0 or games != int(games) or games > 17:
        raise ValueError("Invalid full-season games played")
    if count is not None and (count < 0 or count != int(count)):
        raise ValueError("Invalid full-season opportunity count")
    if games == 0:
        reason = ("zero_games_conflicts_with_production" if count not in (None, 0) or yards not in (None, 0)
                  else "zero_games_without_participation_evidence")
        return [None] * 3, reason
    # Full-season rates use their own full-season numerator, never the frozen regular-season total.
    return [float(games), count / games if games > 0 and count is not None else None,
            yards / games if games > 0 and yards is not None else None], "observed_games"


def build(dataset_dir, raw_dir, output_dir, review_path=None):
    if output_dir.exists():
        raise FileExistsError(f"Use a new exposure directory: {output_dir}")
    manifest, indexed, rows = source_rows(dataset_dir)
    review_path = review_path or Path(__file__).resolve().parents[1] / "config/player_exposure_source_review.json"
    review = json.loads(review_path.read_text())
    conflicts = {(entry["season"], entry["player_id"]): entry for entry in review["conflicts"]}
    if len(conflicts) != len(review["conflicts"]) or any(entry["resolution"] != "mask_games_and_rates" for entry in conflicts.values()):
        raise ValueError("Duplicate or unsupported participation review decision")
    sources, records, coverage = {}, {}, Counter()
    for row in rows:
        values = []
        reasons = []
        for history in row["history"]:
            if not history["roster_verified"] or not any(history["observed_mask"]):
                value, reason = [None] * 3, "unverified_or_unobserved_history"
            else:
                path = raw_dir / f"{history['year']}_{row['player_id']}.json"
                snapshot = json.loads(path.read_text())  # Missing required requests fail; no network fallback.
                value, reason = parse_record(snapshot, history["year"], row["player_id"], row["position"])
                conflict = conflicts.get((history["year"], row["player_id"]))
                if conflict is not None:
                    if value[0] != conflict["reported_games"]:
                        raise ValueError("Reviewed participation source changed; revisit its evidence")
                    value, reason = [None] * 3, "independent_participation_conflict"
                sources[str(path)] = {"sha256": digest(path), "url": snapshot["url"], "retrieved_at": snapshot["retrieved_at"]}
            values.append(value)
            reasons.append(reason)
            coverage[f"{history['year']}/{row['position']}/{reason}"] += 1
        records[row["example_id"]] = {"values": values, "reasons": reasons}
    expected = {key for key, row in indexed.items() if row["cohort"] == "transfer"}
    if set(records) != expected:
        raise ValueError("Exposure view must preserve all pre-2025 transfer examples")
    output_dir.mkdir(parents=True)
    write_json(output_dir / "exposure.json", records)
    report = {"dataset_version": "player-exposure-development-v1", "base_flat_sha256": manifest["outputs"]["flat.jsonl"]["sha256"],
              "base_manifest_sha256": digest(dataset_dir / "manifest.json"), "sources": sources,
              "source_review": {"path": str(review_path), "sha256": digest(review_path), **review},
              "feature_names": ["prior_full_season_games_played", "prior_full_season_count_per_game", "prior_full_season_yards_per_game"],
              "horizon": "Completed prior full season including postseason; ESPN cumulative season-type-3 statistics. Existing regular-season features and targets are retained separately.",
              "participation_limit": "Reported games played is not injury status, starts, snaps or full-game workload. Missing/inconsistent values remain unknown.",
              "coverage": dict(sorted(coverage.items())), "rows": len(records), "test_2025_evaluated": False,
              "unique_source_snapshots": len(sources), "coverage_unit": "History slots across development transfer examples; repeated athlete-season sources are shared",
              "exposure_sha256": digest(output_dir / "exposure.json"), "script_sha256": digest(__file__)}
    write_json(output_dir / "manifest.json", report)
    write_json(output_dir / "history_trends.json", history_trends(rows, records))
    return report


def history_trends(rows, exposure):
    """Describe adjacent past seasons; never interpret exposure loss as an injury diagnosis."""
    transitions = {}
    for row in rows:
        values = exposure[row["example_id"]]["values"]
        for index in (0, 1):
            earlier, later = values[index:index + 2]
            if any(value is None for pair in (earlier, later) for value in pair) or min(earlier[0], later[0]) <= 0:
                continue
            key = (row["player_id"], row["position"], row["history"][index]["year"])
            pair = (earlier, later)
            if key in transitions and transitions[key] != pair:
                raise ValueError("Conflicting adjacent-season exposure values")
            transitions[key] = pair
    report = {}
    for position in POSITIONS:
        report[position] = {}
        for label, minimum_games in (("all_observed", 1), ("both_seasons_at_least_7_games", 7)):
            pairs = [pair for key, pair in transitions.items() if key[1] == position and min(pair[0][0], pair[1][0]) >= minimum_games]
            if not pairs:
                report[position][label] = {"transitions": 0}
                continue
            rate_change = np.array([later[2] - earlier[2] for earlier, later in pairs])
            total_change = np.array([later[0] * later[2] - earlier[0] * earlier[2] for earlier, later in pairs])
            report[position][label] = {"transitions": len(pairs), "median_yards_per_game_change": float(np.median(rate_change)),
                                       "median_season_yards_change": float(np.median(total_change)),
                                       "yards_per_game_decline_fraction": float(np.mean(rate_change < -1e-8)),
                                       "season_yards_decline_fraction": float(np.mean(total_change < -1e-8)),
                                       "season_declines_with_stable_or_higher_rate": int(np.sum((total_change < -1e-8) & (rate_change >= -1e-8)))}
    return {"by_position": report, "test_2025_evaluated": False,
            "scope": "Unique consecutive observed prior seasons among eventual development-cohort transfers; full-season totals/rates only. Not an aging effect, health assessment, or estimate for all college players."}


def load_exposure(directory, base_manifest, rows):
    manifest = json.loads((directory / "manifest.json").read_text())
    path = directory / "exposure.json"
    if (manifest["dataset_version"] != "player-exposure-development-v1" or
            manifest["base_flat_sha256"] != base_manifest["outputs"]["flat.jsonl"]["sha256"] or
            digest(path) != manifest["exposure_sha256"] or manifest["test_2025_evaluated"]):
        raise ValueError("Exposure data/hash/2025 guard mismatch")
    for source, provenance in manifest["sources"].items():
        if digest(source) != provenance["sha256"]:
            raise ValueError("Exposure raw-source hash mismatch")
    if "source_review" in manifest and digest(manifest["source_review"]["path"]) != manifest["source_review"]["sha256"]:
        raise ValueError("Exposure participation-review hash mismatch")
    exposure = json.loads(path.read_text())
    for key, record in exposure.items():
        if key not in rows or rows[key]["cohort"] != "transfer" or rows[key]["outcome_year"] >= 2025:
            raise ValueError("Unexpected exposure example")
        values = record["values"]
        if len(values) != 3 or any(len(pair) != 3 for pair in values):
            raise ValueError("Invalid exposure shape")
        if any(v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v))
               for pair in values for v in pair):
            raise ValueError("Nonfinite exposure feature")
        for games, count_rate, yards_rate in values:
            if games is None and (count_rate is not None or yards_rate is not None):
                raise ValueError("Per-game rates require known games")
            if games is not None and (games <= 0 or games != int(games) or games > 17):
                raise ValueError("Invalid observed games in exposure view")
            if count_rate is not None and count_rate < 0:
                raise ValueError("Negative opportunity rate")
    expected = {key for key, row in rows.items() if row["cohort"] == "transfer"}
    if set(exposure) != expected:
        raise ValueError("Exposure view drops eligible transfer rows")
    return manifest, exposure


class ExposurePreprocessor(Preprocessor):
    """Preserve original moments; fit added exposure moments on transfer training only."""

    def fit_exposure(self, training, exposure, mode):
        if mode not in ("masked_exposure", "games", "games_and_totals", "games_and_rates"):
            raise ValueError("Unknown exposure feature mode")
        self.exposure_mode = mode
        self.exposure_mean, self.exposure_scale = [], []
        for position in POSITIONS:
            selected = [row for row in training if row["position"] == position]
            values = self.exposure_values(selected, exposure).reshape(-1, 3)
            mean, scale = moments(values, np.isfinite(values))
            self.exposure_mean.append(mean)
            self.exposure_scale.append(scale)
        self.exposure_mean, self.exposure_scale = np.array(self.exposure_mean), np.array(self.exposure_scale)
        self.fit_exposure_ids = [row["example_id"] for row in training]
        self.exposure = exposure
        return self

    def exposure_values(self, rows, exposure):
        values = np.array([exposure[row["example_id"]]["values"] for row in rows], dtype=float)
        if self.exposure_mode == "games_and_totals":
            values[:, :, 1:] *= values[:, :, :1]
        return values

    def features(self, rows):
        features = super().features(rows)
        values = self.exposure_values(rows, self.exposure)
        observed = np.isfinite(values)
        if self.exposure_mode == "games":
            observed[:, :, 1:] = False
        elif self.exposure_mode == "masked_exposure":
            observed[:] = False
        positions = position_indices(rows)
        scaled = np.where(observed, (values - self.exposure_mean[positions, None, :]) / self.exposure_scale[positions, None, :], 0)
        features["sequence"] = np.concatenate((features["sequence"], scaled, observed), axis=2).astype(np.float32)
        features["player"] = np.concatenate((features["sequence"].reshape(len(rows), -1), np.eye(4)[positions]), axis=1).astype(np.float32)
        features["missing"] &= ~observed.any(axis=(1, 2))
        return features

    def metadata(self):
        # The sidecar can contain thousands of rows; record fitted IDs, not a copy in every checkpoint.
        values = {key: value for key, value in vars(self).items() if key != "exposure"}
        proxy = Preprocessor()
        proxy.__dict__.update(values)
        result = proxy.metadata()
        result["fit_exposure_count"] = len(self.fit_exposure_ids)
        result["fit_exposure_ids_sha256"] = hashlib.sha256(json.dumps(self.fit_exposure_ids).encode()).hexdigest()
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fetch", "build", "plan"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/processed/phase1"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/espn_exposure"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/player_exposure"))
    parser.add_argument("--max-requests", type=int, default=2200)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--transport", choices=("urllib", "curl"), default="urllib")
    parser.add_argument("--source-review", type=Path, default=Path("config/player_exposure_source_review.json"))
    args = parser.parse_args()
    if args.mode == "fetch":
        fetch(args.dataset_dir, args.raw_dir, args.max_requests, args.workers, args.transport)
    elif args.mode == "build":
        report = build(args.dataset_dir, args.raw_dir, args.output_dir, args.source_review)
        print(f"Built exposure features for {report['rows']} development transfers")
    else:
        _, _, rows = source_rows(args.dataset_dir)
        needed = requests_for(rows)
        print(json.dumps({"required_snapshots": len(needed), "uncached": sum(not (args.raw_dir / f"{y}_{p}.json").exists() for y, p in needed)}))


if __name__ == "__main__":
    main()
