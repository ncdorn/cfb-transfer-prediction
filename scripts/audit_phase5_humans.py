"""Audit saved Fantrax archive snapshots and exactly match eligible human projections."""

import argparse
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path

from phase0_audit import normalized_name
from phase2_models import digest, load_dataset
from run_phase2 import write_json


SOURCES = (
    ("2023_qb", 2023, "2023-cff-quarterback-rankings-profiles-and-projections"),
    ("2024_qb", 2024, "2024-cff-quarterback-rankings-and-projections-qbs-13-24"),
    ("2023_wr", 2023, "2023-cff-wide-receiver-rankings-profiles-and-projections"),
)


def fetch(directory):
    """Save response bytes and access failures; an unavailable source is never scored."""
    if directory.exists():
        raise FileExistsError(f"Use a new human audit directory: {directory}")
    directory.mkdir(parents=True)

    def snapshot(url, path):
        record = {"url": url, "retrieved_at": datetime.now(timezone.utc).isoformat()}
        try:
            with urllib.request.urlopen(url, timeout=20) as response:
                data = response.read()
                record["status"] = response.status
        except (urllib.error.URLError, TimeoutError) as error:
            return {**record, "error": str(error)}
        path.write_bytes(data)
        return {**record, "path": str(path), "sha256": digest(path), "bytes": len(data)}

    sources = []
    for name, year, slug in SOURCES:
        url = f"https://fantraxhq.com/{slug}/"
        source = {"id": name, "outcome_year": year, "url": url, "author": "John Laub", "eligible": False,
                  "blockers": ["Pre-cutoff archived version not verified", "Projection horizon not verified"]}
        source["current"] = snapshot(url, directory / f"{name}_current.txt")
        query = urllib.parse.urlencode({"url": url, "output": "json", "filter": "statuscode:200", "to": f"{year}0731235959"})
        source["archive_index"] = snapshot("https://web.archive.org/cdx/search/cdx?" + query, directory / f"{name}_archive_index.txt")
        if "path" in source["archive_index"]:
            captures = json.loads(Path(source["archive_index"]["path"]).read_text())[1:]
            source["pre_cutoff_captures"] = len(captures)
            if captures:
                capture = max(captures, key=lambda row: row[1])
                source["archived_version"] = snapshot(f"https://web.archive.org/web/{capture[1]}id_/{capture[2]}",
                                                       directory / f"{name}_archived.html")
                source["archived_version"]["capture_timestamp"] = capture[1]
            else:
                source["blockers"] = ["No pre-cutoff captures returned by archive index", "Projection horizon not verified"]
        sources.append(source)
        print(f"Saved human source evidence: {name}", flush=True)
    write_json(directory / "audit.json", {"sources": sources, "verified_projections": 0, "status": "pending_content_audit"})


class ProjectionPage(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tables, self.headings, self.text = [], [], []
        self.table = self.row = self.cell = self.heading = None

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.table = []
        elif tag == "tr":
            self.row = []
        elif tag in ("td", "th"):
            self.cell = []
        elif tag == "h4":
            self.heading = []

    def handle_data(self, data):
        self.text.append(data)
        if self.cell is not None:
            self.cell.append(data)
        if self.heading is not None:
            self.heading.append(data)

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cell is not None:
            if self.row is not None:
                self.row.append(" ".join(" ".join(self.cell).split()))
            self.cell = None
        elif tag == "tr" and self.row is not None:
            if self.table is not None:
                self.table.append(self.row)
            self.row = None
        elif tag == "table" and self.table is not None:
            self.tables.append(self.table)
            self.table = None
        elif tag == "h4" and self.heading is not None:
            self.headings.append(" ".join("".join(self.heading).split()))
            self.heading = None


def audit(directory, dataset_dir):
    path = directory / "audit.json"
    result = json.loads(path.read_text())
    manifest, rows = load_dataset(dataset_dir)
    source_path = dataset_dir / "source.jsonl"
    if digest(source_path) != manifest["outputs"]["source.jsonl"]["sha256"]:
        raise ValueError("Dataset source hash mismatch")
    eligible = {}
    for line in source_path.open():
        source = json.loads(line)
        if source["example_id"] in rows and source["cohort"] == "transfer":
            key = (source["outcome_year"], source["position"], normalized_name(source["player_name"]))
            eligible.setdefault(key, []).append(source)
    matched, exclusions = [], []
    for source in result["sources"]:
        source["eligible"] = False
        for field in ("current", "archive_index", "archived_version"):
            snapshot = source.get(field, {})
            if "path" in snapshot and digest(snapshot["path"]) != snapshot["sha256"]:
                raise ValueError("Human source snapshot hash mismatch")
        snapshot = source.get("archived_version", {})
        if "path" not in snapshot:
            continue
        if snapshot["capture_timestamp"] >= f"{source['outcome_year']}0801000000":
            raise ValueError("Human snapshot is at or after the prediction cutoff")
        page = ProjectionPage()
        html = Path(snapshot["path"]).read_text()
        page.feed(html)
        publication = re.search(r'"datePublished"\s*:\s*"([^"]+)"', html)
        source["publication_date_evidence"] = publication.group(1) if publication else None
        # A points/average ratio alone is not independent evidence of the forecast horizon.
        if "Average: 12 games" not in " ".join(" ".join(page.text).split()):
            source["blockers"] = ["No explicit 12-game or regular-season projection horizon in the archived page"]
            continue
        source["horizon_evidence"] = "Average: 12 games"
        source["eligible"] = True
        source["blockers"] = []
        tables = [table for table in page.tables if table and table[0][:2] == ["Player", "Passing Yards"]]
        if len(tables) != 1:
            raise ValueError("Expected one archived quarterback projection table")
        schools = {}
        for heading in page.headings:
            if ", " in heading:
                name, school = heading.rsplit(", ", 1)
                schools.setdefault(normalized_name(name), set()).add(school)
        for cells in tables[0][1:]:
            name = normalized_name(cells[0])
            matches = eligible.get((source["outcome_year"], "QB", name), [])
            if len(matches) != 1 or schools.get(name) != {matches[0]["school"]}:
                exclusions.append({"source_id": source["id"], "name": cells[0],
                                   "reason": "No unique exact name and destination match in the frozen eligible cohort"})
                continue
            match = matches[0]
            matched.append({"example_id": match["example_id"], "source_id": source["id"],
                            "player_name": cells[0], "destination": match["school"],
                            "outcome_year": match["outcome_year"], "position": "QB",
                            "prediction": [None, float(cells[1].replace(",", ""))],
                            "target_mask": [False, True], "snapshot_sha256": snapshot["sha256"],
                            "matching_evidence": next(h for h in page.headings if normalized_name(h.split(", ")[0]) == name)})
    if len({record["example_id"] for record in matched}) != len(matched):
        raise ValueError("Duplicate human projections require version adjudication")
    result.update(verified_projections=len(matched), projections=matched, exclusions=exclusions,
                  status="partial_coverage" if matched else "unavailable_unverified_versions_or_horizons",
                  dataset_source_sha256=digest(source_path))
    write_json(path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, default=Path("outputs/phase5/human_audit"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/processed/phase1"))
    parser.add_argument("--fetch", action="store_true", help="Retrieve new evidence into a new audit directory")
    args = parser.parse_args()
    if args.fetch:
        fetch(args.audit_dir)
    result = audit(args.audit_dir, args.dataset_dir)
    print(f"Verified {result['verified_projections']} covered transfer projections; {result['status']}")


if __name__ == "__main__":
    main()
