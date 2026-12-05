"""Checks for portable artifact paths and fail-fast bundle verification."""

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import package_reproduction_artifacts as package
import reproduce_release as reproduce


class ReproductionTests(unittest.TestCase):
    def test_paths_reject_report_credentials_and_escape(self):
        for name in ("final_report/main.tex", ".env", "data/../.env", "/etc/passwd", "."):
            with self.subTest(name=name), self.assertRaises(ValueError):
                package.relative_path(name)
        self.assertEqual(package.relative_path(package.ROOT / "scripts/audit_2025_outcomes.py"),
                         Path("scripts/audit_2025_outcomes.py"))

    def test_modified_artifact_fails_verification(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config").mkdir()
            (root / "data").mkdir()
            config = root / "config/frozen.json"
            data = root / "data/sample.json"
            config.write_text("{}\n")
            data.write_text("original\n")
            manifest = {"config_sha256": package.digest(config), "files": {"data/sample.json": package.digest(data)}}

            def digest_relative(path):
                return hashlib.sha256((root / path).read_bytes()).hexdigest()

            with patch.object(reproduce, "CONFIG", Path("config/frozen.json")), patch.object(
                    reproduce.final, "digest", side_effect=digest_relative):
                reproduce.verify_artifacts(manifest)
                data.write_text("changed\n")
                with self.assertRaisesRegex(ValueError, "Artifact hash mismatch"):
                    reproduce.verify_artifacts(manifest)
                manifest["files"] = {"scripts/extra.py": "invalid"}
                with self.assertRaisesRegex(ValueError, "Invalid bundled artifact"):
                    reproduce.verify_artifacts(manifest)


if __name__ == "__main__":
    unittest.main()
