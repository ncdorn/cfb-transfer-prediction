"""Build matching full-season production-rate and reported-appearance development labels."""

import argparse
import json
import math
import re
import subprocess
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from phase0_audit import normalized_name
from phase2_models import digest
from player_exposure import ESPN_ROOT, parse_record, source_rows, source_url
from run_phase2 import write_json


def source_paths(row, raw_dir, history_raw_dir):
    year, player = row["outcome_year"], row["player_id"]
    if year not in (2021, 2022, 2023, 2024) or not re.fullmatch(r"\d+", player):
        raise ValueError("Rate labels accept only pre-2025 transfer outcomes")
    cached = history_raw_dir / f"{year}_{player}.json"
    stats = cached if cached.exists() else raw_dir / f"stats_{year}_{player}.json"
    identity = raw_dir / f"athlete_{year}_{player}.json"
    return ((stats, source_url(year, player)),
            (identity, f"{ESPN_ROOT}/{year}/athletes/{player}"))


def fetch(dataset_dir, raw_dir, history_raw_dir, max_requests, workers):
    _, _, rows = source_rows(dataset_dir)
    pending = dict(item for row in rows for item in source_paths(row, raw_dir, history_raw_dir) if not item[0].exists())
    if len(pending) > max_requests or not 1 <= workers <= 8:
        raise ValueError(f"Invalid workers/request ceiling; need {len(pending)} new requests")
    if not pending:
        print("All rate-target sources are cached")
        return
    raw_dir.mkdir(parents=True, exist_ok=True)
    # One native client reuses connections instead of starting a TLS session for every record.
    with tempfile.TemporaryDirectory(prefix="cfb-rate-sources-") as directory:
        root, lines, lookup = Path(directory), [], {}
        for index, (path, url) in enumerate(pending.items()):
            if index:
                lines.append("next")
            body_path = root / f"{index}.json"
            lines.extend(["url = " + json.dumps(url), "output = " + json.dumps(str(body_path)),
                          r'write-out = "%{url_effective}\t%{http_code}\n"', "silent", "show-error", "max-time = 45"])
            lookup[url] = path, body_path
        config = root / "requests.conf"
        config.write_text("\n".join(lines) + "\n")
        completed = subprocess.run(["curl", "--parallel", "--parallel-max", str(workers), "--config", str(config)],
                                   capture_output=True)
        seen, failures = set(), []
        for line in completed.stdout.decode().splitlines():
            url, code = line.split("\t")
            if url not in lookup or url in seen:
                raise ValueError("Unexpected or duplicate rate-source response")
            seen.add(url)
            path, body_path = lookup[url]
            status = int(code)
            if status not in (200, 204, 404):
                failures.append(f"HTTP {status}: {url}")
                continue
            if path.exists():
                raise FileExistsError(path)
            record = json.loads(body_path.read_text()) if status == 200 else None
            write_json(path, {"url": url, "retrieved_at": datetime.now(timezone.utc).isoformat(),
                              "http_status": status, "record": record, "transport": "curl-batch"})
        if completed.returncode or failures or seen != set(lookup):
            raise RuntimeError(f"Rate-source batch failed; valid cache preserved, no retries: {failures}; {completed.stderr.decode().strip()}")
    print(f"Saved {len(seen)} rate-target source snapshots")


def build(dataset_dir, raw_dir, history_raw_dir, cfbd_raw_dir, output_dir, review_path):
    if output_dir.exists():
        raise FileExistsError(f"Use a new label directory: {output_dir}")
    manifest, _, rows = source_rows(dataset_dir)
    review = json.loads(review_path.read_text())
    conflicts = {(r["season"], r["player_id"]): r for r in review["conflicts"]}
    teams, sources, labels, coverage = {}, {}, {}, Counter()
    for year in (2021, 2022, 2023, 2024):
        path = cfbd_raw_dir / f"teams_fbs_{year}.json"
        payload = json.loads(path.read_text())
        entries = payload["records"]
        teams[year] = {entry["school"]: str(entry["id"]) for entry in entries}
        if not entries or len(teams[year]) != len(entries):
            raise ValueError("Invalid or duplicate FBS team identity mapping")
        sources[str(path)] = {"sha256": digest(path), "url": payload["url"], "retrieved_at": payload["retrieved_at"]}
    for row in rows:
        year, player = row["outcome_year"], row["player_id"]
        (stats_path, stats_url), (identity_path, identity_url) = source_paths(row, raw_dir, history_raw_dir)
        stats, identity = (json.loads(path.read_text()) for path in (stats_path, identity_path))
        for path, snapshot, url in ((stats_path, stats, stats_url), (identity_path, identity, identity_url)):
            if snapshot["url"] != url or datetime.fromisoformat(snapshot["retrieved_at"]).tzinfo is None:
                raise ValueError("Rate source URL/retrieval provenance mismatch")
            sources[str(path)] = {"sha256": digest(path), "url": url, "retrieved_at": snapshot["retrieved_at"]}
        values, reason = [None] * 3, "identity_source_unavailable"
        if identity["http_status"] == 200:
            record = identity["record"]
            expected_team = teams[year][row["school"]]
            if str(record["id"]) != player or f"/seasons/{year}/athletes/{player}" not in record["$ref"]:
                raise ValueError("Rate-label athlete/season identity mismatch")
            if normalized_name(record["fullName"]) != normalized_name(row["player_name"]):
                reason = "unverified_name_alias"
            elif not record.get("team") or not re.search(rf"/seasons/{year}/teams/{expected_team}(?:\?|$)", record["team"]["$ref"]):
                reason = "destination_team_disagreement"
            else:
                games_rates, reason = parse_record(stats, year, player, row["position"])
                conflict = conflicts.get((year, player))
                if conflict:
                    if games_rates[0] != conflict["reported_games"] or conflict["resolution"] != "mask_games_and_rates":
                        raise ValueError("Revisit changed participation-review evidence")
                    games_rates, reason = [None] * 3, "independent_participation_conflict"
                values = [games_rates[1], games_rates[2], games_rates[0]]
        elif identity["http_status"] not in (404, 204):
            raise ValueError("Unsuccessful identity response")
        labels[row["example_id"]] = {"values": values, "mask": [value is not None for value in values], "status": reason}
        coverage[f"{year}/{row['position']}/{reason}"] += 1
    output_dir.mkdir(parents=True)
    write_json(output_dir / "labels.json", labels)
    report = {"dataset_version": "full-season-rates-development-v1", "label_order": ["count_per_game", "yards_per_game", "reported_games"],
              "base_flat_sha256": manifest["outputs"]["flat.jsonl"]["sha256"],
              "labels_sha256": digest(output_dir / "labels.json"), "sources": sources,
              "review": {"path": str(review_path), "sha256": digest(review_path)}, "coverage": dict(sorted(coverage.items())),
              "horizon": "Matching full-season numerator and reported games, including postseason; distinct from the regular-season benchmark",
              "availability_limit": "Unknown and zero-default games remain masked; reported-game error is conditional on available positive participation labels, not an injury/no-appearance probability",
              "script_sha256": digest(__file__), "test_2025_evaluated": False}
    write_json(output_dir / "manifest.json", report)
    print(f"Built rate/appearance labels for {len(labels)} transfers")
    return report


def load_labels(directory, manifest, rows):
    meta = json.loads((directory / "manifest.json").read_text())
    if (meta["dataset_version"] != "full-season-rates-development-v1" or meta["test_2025_evaluated"] or
            meta["base_flat_sha256"] != manifest["outputs"]["flat.jsonl"]["sha256"] or
            meta["labels_sha256"] != digest(directory / "labels.json")):
        raise ValueError("Rate-label manifest/hash/2025 guard mismatch")
    for path, source in meta["sources"].items():
        if digest(path) != source["sha256"]:
            raise ValueError("Rate-label source hash mismatch")
    if digest(meta["review"]["path"]) != meta["review"]["sha256"]:
        raise ValueError("Rate-label review hash mismatch")
    labels = json.loads((directory / "labels.json").read_text())
    expected = {key for key, row in rows.items() if row["cohort"] == "transfer"}
    if set(labels) != expected:
        raise ValueError("Rate labels must retain exactly the development transfer rows")
    for key, label in labels.items():
        values, mask = label["values"], label["mask"]
        if rows[key]["outcome_year"] >= 2025 or len(values) != 3 or mask != [v is not None for v in values]:
            raise ValueError("Invalid rate-label shape/mask/year")
        if any(value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))) for value in values):
            raise ValueError("Invalid numeric rate label")
        if any(value is not None and not math.isfinite(value) for value in values):
            raise ValueError("Nonfinite rate label")
        if values[2] is None and any(mask[:2]):
            raise ValueError("Rates require observed positive games")
        if values[2] is not None and (not 1 <= values[2] <= 17 or values[2] != int(values[2])):
            raise ValueError("Invalid reported-game label")
        if values[0] is not None and values[0] < 0:
            raise ValueError("Negative count-rate label")
    return meta, labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "fetch", "build"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/processed/phase1"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/espn_rate_targets"))
    parser.add_argument("--history-raw-dir", type=Path, default=Path("data/raw/espn_exposure"))
    parser.add_argument("--cfbd-raw-dir", type=Path, default=Path("data/raw/cfbd"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/rate_targets"))
    parser.add_argument("--source-review", type=Path, default=Path("config/player_exposure_source_review.json"))
    parser.add_argument("--max-requests", type=int, default=2500)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.mode == "fetch":
        fetch(args.dataset_dir, args.raw_dir, args.history_raw_dir, args.max_requests, args.workers)
    elif args.mode == "build":
        build(args.dataset_dir, args.raw_dir, args.history_raw_dir, args.cfbd_raw_dir, args.output_dir, args.source_review)
    else:
        _, _, rows = source_rows(args.dataset_dir)
        needed = {path for row in rows for path, _ in source_paths(row, args.raw_dir, args.history_raw_dir) if not path.exists()}
        print(f"Required new rate-target requests: {len(needed)}")


if __name__ == "__main__":
    main()
