"""Package the frozen final-results artifacts; never include the final report or credentials."""

import argparse
import hashlib
import io
import json
import subprocess
import tarfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG = Path("config/regular_season_rates_final_v2.json")
REHEARSAL = Path("outputs/regular_season_rates/finalization/stage4_destination_2026_12_02/rehearsal")
FINAL = Path("outputs/regular_season_rates/finalization/stage5_2026_12_02/refit")
AUDIT = Path("data/processed/regular_season_participation/outcomes-2025-v1/accepted_outcome_audit.json")
MANIFEST = "outputs/reproduction/manifest.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative_path(path):
    path = Path(path)
    if path.is_absolute():
        path = path.relative_to(ROOT)
    if (".." in path.parts or not path.parts
            or (path.parts[0] not in ("data", "outputs", "scripts", "config") and path.as_posix() != "uv.lock")):
        raise ValueError(f"Unexpected artifact path: {path}")
    return path


def inventory():
    config = json.loads((ROOT / CONFIG).read_text())
    audit = json.loads((ROOT / AUDIT).read_text())
    tracked = set(subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True).splitlines())
    files = {}
    evidence_paths = {}

    def include(path, expected=None):
        relative = relative_path(path)
        source = ROOT / relative
        if not source.resolve().is_relative_to(ROOT):
            raise ValueError(f"Artifact resolves outside repository: {path}")
        actual = digest(source)
        if expected is not None and actual != expected:
            raise ValueError(f"Frozen artifact changed: {path}")
        if relative.as_posix() not in tracked:
            if relative.parts[0] not in ("data", "outputs"):
                raise ValueError(f"Required code is not tracked: {relative}")
            files[relative.as_posix()] = actual
        return relative.as_posix()

    for path, expected in config["pinned_inputs"].items():
        include(path, expected)
    for directory in (REHEARSAL, FINAL):
        run = json.loads((ROOT / directory / "run.json").read_text())
        for fit in run["fits"]:
            include(fit["checkpoint"], fit["sha256"])
            if "pretraining_checkpoint" in fit:
                include(fit["pretraining_checkpoint"], fit["pretraining_sha256"])
        for name in ("run.json", "predictions.jsonl", "report.json") if directory == REHEARSAL else (
                "run.json", "predictions.jsonl", "prediction_seal.json", "test_report.json",
                "evaluation_started.json", "evaluation_ledger.json"):
            include(directory / name)
    include(AUDIT)
    include(audit["labels_path"], audit["labels_sha256"])
    for path, expected in audit["evidence_sha256"].items():
        evidence_paths[path] = include(path, expected)
    return {"config_sha256": digest(ROOT / CONFIG), "files": dict(sorted(files.items())),
            "audit_evidence_paths": evidence_paths}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = inventory()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    checksum = Path(str(args.output) + ".sha256")
    if args.output.exists() or checksum.exists():
        raise FileExistsError("Use a new archive and checksum filename")
    with args.output.open("xb") as stream, tarfile.open(fileobj=stream, mode="w:gz") as archive:
        for name in manifest["files"]:
            archive.add(ROOT / name, arcname=name, recursive=False)
        content = (json.dumps(manifest, indent=2) + "\n").encode()
        member = tarfile.TarInfo(MANIFEST)
        member.size = len(content)
        archive.addfile(member, io.BytesIO(content))
    with checksum.open("x") as stream:
        stream.write(f"{digest(args.output)}  {args.output.name}\n")
    print(f"Packaged {len(manifest['files'])} files: {args.output} ({args.output.stat().st_size:,} bytes)")
    print(f"Checksum: {checksum}")


if __name__ == "__main__":
    main()
