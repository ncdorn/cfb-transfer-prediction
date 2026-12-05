import copy
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import audit_reserved_histories as audit
import build_rate_dataset as rates


def example():
    row = {"example_id": "transfer:2025:1:B", "cohort": "transfer", "outcome_year": 2025,
           "player_id": "1", "player_name": "Test Player", "position": "WR", "school": "B",
           "cutoff": "2025-08-01T00:00:00Z", "outcome_label_reserved": True,
           "totals": [None, None], "totals_mask": [False, False], "games_played": None,
           "games_mask": False, "rates": [None, None], "rate_mask": [False, False], "rate_pair": False,
           "numerator_disagreement": False, "destination_values": [None] * 6}
    row["history"] = [{"year": year, "season_offset": year - 2025, "school": "A", "values": [0.0, 0.0],
                       "observed_mask": [True, True], "roster_verified": True, "roster_present": True,
                       "padding": False, "sources": [], "games_played": None, "games_mask": False,
                       "games_tier": "unknown", "games_status": "not_inventoried",
                       "rates": [None, None], "rate_mask": [False, False]}
                      for year in (2022, 2023, 2024)]
    return row


def evidence(row, gp=12, status="accepted"):
    return [{"player_id": row["player_id"], "school": s["school"], "season": s["year"],
             "original_names": [row["player_name"]], "label_status": status,
             "games_played": gp if status == "accepted" else None, "verification_tier": "game_level",
             "accepted_game_ids": list(range(12)), "excluded_postseason_game_ids": [],
             "numerator_disagreement": None, "uses": [{"example_id": row["example_id"], "role": "history",
                                                        "values": s["values"], "observed_mask": s["observed_mask"]}]}
            for s in row["history"]]


class ReservedHistoryTests(unittest.TestCase):
    def test_inventory_never_creates_outcome_requests(self):
        records, unresolved = audit.inventory_rows([example()], {})
        self.assertEqual(unresolved, [])
        self.assertEqual([r["season"] for r in records], [2022, 2023, 2024])
        self.assertTrue(all(u["role"] == "history" for r in records for u in r["uses"]))

    def test_seal_cutoff_calendar_and_duplicate_guards(self):
        row = example()
        for key, value in (("totals", [1, None]), ("games_played", 1), ("rates", [0, None])):
            changed = copy.deepcopy(row)
            changed[key] = value
            with self.assertRaisesRegex(ValueError, "sealed"):
                audit.inventory_rows([changed], {})
        for mutate in (lambda r: r.update(cutoff="2025-09-01T00:00:00Z"),
                       lambda r: r["history"][0].update(year=2025)):
            changed = copy.deepcopy(row)
            mutate(changed)
            with self.assertRaises(ValueError):
                audit.inventory_rows([changed], {})
        with self.assertRaisesRegex(ValueError, "duplicate"):
            audit.inventory_rows([row, row], {})

    def test_unknown_identity_is_retained_and_invalid_production_rejected(self):
        row = example()
        row["history"][0].update(school=None, roster_verified=False, values=[None, None],
                                 observed_mask=[False, False])
        records, unresolved = audit.inventory_rows([row], {})
        self.assertEqual((len(records), len(unresolved)), (2, 1))
        row["history"][1]["values"][0] = float("nan")
        with self.assertRaisesRegex(ValueError, "production"):
            audit.inventory_rows([row], {})

    def test_overlay_preserves_seal_and_unknown_zero_semantics(self):
        row = example()
        for gp, status, rate_mask in ((12, "accepted", [True, True]), (0, "accepted", [False, False]),
                                      (None, "no_official_name_match", [False, False])):
            result = audit.overlay([row], evidence(row, gp, status), {})[0]
            audit.sealed(result)
            self.assertEqual(result["history"][0]["rate_mask"], rate_mask)
            self.assertEqual(result["history"][0]["games_played"], gp)
            flat, sequence = rates.views(result, [False] * 6)
            self.assertEqual(flat["targets"], [None, None, None])
            self.assertEqual(flat["target_mask"], [False, False, False])
            self.assertEqual(flat["history"], [v for slot in sequence["history"] for v in slot])
        self.assertIsNone(row["history"][0]["games_played"])

    def test_overlay_rejects_changed_accepted_gp_statcrew_and_wrong_join(self):
        row = example()
        baseline = rates.label_index(evidence(row), 14)
        with self.assertRaisesRegex(ValueError, "accepted history GP changed"):
            audit.overlay([row], evidence(row, 11), baseline)
        records = evidence(row)
        records[0]["verification_tier"] = "statcrew_game_level"
        with self.assertRaisesRegex(ValueError, "StatCrew"):
            audit.overlay([row], records, {})
        records = evidence(row)
        records[0]["uses"][0]["values"] = [1.0, 2.0]
        with self.assertRaisesRegex(ValueError, "exact history"):
            audit.overlay([row], records, {})

    def test_zero_gp_audit_checks_official_stats_when_cfbd_stats_are_unknown(self):
        record = evidence(example(), gp=0)[0]
        record.update(evidence={"game_level_gp": 0}, identity={"official_name": "Test Player"})
        record["uses"][0].update(values=[None, None], observed_mask=[False, False])
        ctx = {"official": {"players": [{"name": "Test Player"}], "totals": []}, "excluded": []}
        with patch.object(audit.labels, "cfbd_games", return_value={}), \
                patch.object(audit.labels, "school_season", return_value=({"status": "horizon_accepted"}, ctx, [])), \
                patch.object(audit.labels, "official_regular_totals", return_value=([0, 0], False)) as production:
            result = audit.audit_zero_production(Path("raw"), [record])
            self.assertEqual(len(result), 1)
            self.assertEqual(production.call_count, 3)
            production.return_value = ([1, 4], False)
            with self.assertRaisesRegex(ValueError, "contradicts official production"):
                audit.audit_zero_production(Path("raw"), [record])
    def test_collection_requires_frozen_sample_and_limits_retries(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            config = {"inventory_dir": str(out), "raw_dir": str(out / "raw"),
                      "evidence_dir": str(out), "workers": 1}
            with patch.object(audit, "checked_inventory", return_value=(config, {}, [], {})):
                with self.assertRaisesRegex(ValueError, "Freeze"):
                    audit.collect(Path("config.json"), "seasons", False)
                (out / "validation_contract.json").write_text("{}")
                with self.assertRaisesRegex(ValueError, "workers"):
                    audit.collect(Path("config.json"), "game_level", False, workers=25)
                with patch.object(audit.labels, "collect") as collect:
                    audit.collect(Path("config.json"), "game_level", True, workers=24)
                    args = collect.call_args.args[0]
                    self.assertEqual(args.seasons, [2022, 2023, 2024])
                    self.assertEqual(args.raw_dir, out / "raw")
                    self.assertEqual(args.workers, 24)
                    with self.assertRaisesRegex(ValueError, "already been used"):
                        audit.collect(Path("config.json"), "game_level", True)
                attempts = json.loads((out / "collection.json").read_text())
                self.assertEqual(attempts[0]["status"], "complete")

    def test_frozen_sample_and_helper_bytes_are_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            config_path = out / "config.json"
            config_path.write_text("{}")
            sample, helper = out / "validation_sample.jsonl", out / "helper.py"
            sample.write_text("[]\n")
            helper.write_text("# frozen\n")
            config = {"inventory_dir": str(out), "evidence_dir": str(out)}
            audit.write_json(out / "report.json", {"config_sha256": audit.labels.digest(config_path),
                                                   "outputs": {}, "inputs": {}})
            audit.write_json(out / "validation_contract.json", {
                "config_sha256": audit.labels.digest(config_path), "sample_sha256": audit.labels.digest(sample),
                "helpers": {str(helper): audit.labels.digest(helper)}})
            with patch.object(audit, "load_inputs", return_value=(config, {}, [], {})):
                audit.checked_inventory(config_path)
                sample.write_text("[1]\n")
                with self.assertRaisesRegex(ValueError, "sample/contract changed"):
                    audit.checked_inventory(config_path)
                sample.write_text("[]\n")
                helper.write_text("# changed\n")
                with self.assertRaisesRegex(ValueError, "implementation changed"):
                    audit.checked_inventory(config_path)

    def test_retry_pass_does_not_repeat_access_denials(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            raw = out / "raw"
            url = "https://example.org/sports/football/stats/2024"
            _, meta = audit.labels.op.raw_paths(url, raw)
            meta.parent.mkdir(parents=True)
            saved = {"url": url, "http_status": None, "error": "URLError: Tunnel connection failed: 403 Forbidden"}
            audit.write_json(meta, saved)
            (out / "validation_contract.json").write_text("{}")
            config = {"inventory_dir": str(out), "raw_dir": str(raw), "evidence_dir": str(out), "workers": 1}

            def collect(args):
                audit.labels.op.fetch(url, "test", 1.5, raw, reuse=False)

            with patch.object(audit, "checked_inventory", return_value=(config, {}, [], {})), \
                    patch.object(audit.labels, "collect", side_effect=collect), \
                    patch.object(audit.labels.op, "fetch", return_value=(saved, None)) as fetch:
                audit.collect(Path("config.json"), "game_level", True)
                self.assertIs(fetch.call_args.args[-1], True)
            attempt = json.loads((out / "collection.json").read_text())[0]
            self.assertEqual(attempt["network_requests"], 0)
            self.assertEqual(attempt["requests"][0]["retry_skipped"], "access denial or unavailable URL")

    def test_explicit_transport_recovery_never_retries_origin_denials(self):
        for status, error, expected_reuse in (
                (None, "URLError: Tunnel connection failed: 403 Forbidden", False),
                (403, "HTTP 403", True)):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as directory:
                out = Path(directory)
                raw = out / "raw"
                url = "https://example.org/sports/football/stats/2024"
                _, meta = audit.labels.op.raw_paths(url, raw)
                meta.parent.mkdir(parents=True)
                saved = {"url": url, "http_status": status, "error": error}
                audit.write_json(meta, saved)
                (out / "validation_contract.json").write_text("{}")
                config = {"inventory_dir": str(out), "raw_dir": str(raw), "evidence_dir": str(out),
                          "workers": 1, "recover_sandbox_proxy_failures": True}

                def collect(args):
                    audit.labels.op.fetch(url, "test", 1.5, raw, reuse=False)

                with patch.object(audit, "checked_inventory", return_value=(config, {}, [], {})), \
                        patch.object(audit.labels, "collect", side_effect=collect), \
                        patch.object(audit.labels.op, "fetch", return_value=(saved, None)) as fetch:
                    audit.collect(Path("config.json"), "game_level", True)
                    self.assertIs(fetch.call_args.args[-1], expected_reuse)

    def test_failed_validation_never_publishes_overlay(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            config_path = out / "config.json"
            config_path.write_text("{}")
            config = {"evidence_dir": str(out), "output_dir": str(out / "overlay")}
            (out / "validation_contract.json").write_text("{}")
            with patch.object(audit, "checked_inventory", return_value=(config, {}, [], {})):
                for validation in (None, {"support_met": False, "agreement_met": True},
                                    {"support_met": True, "agreement_met": False}):
                    audit.write_json(out / "report.json", {"config_sha256": audit.labels.digest(config_path),
                                                           "outputs": {}, "validation": validation})
                    with self.assertRaisesRegex(ValueError, "validation support/agreement gate failed"):
                        audit.finalize(config_path)
                    self.assertFalse((out / "overlay").exists())

    def test_published_overlay_reproduces_views_and_detects_changed_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            dataset, proof = out / "dataset", out / "evidence"
            dataset.mkdir()
            proof.mkdir()
            config_path = out / "config.json"
            config_path.write_text("{}")
            config = {"evidence_dir": str(proof), "dataset_dir": str(dataset),
                      "output_dir": str(out / "overlay"), "contract_version": "test",
                      "dataset_manifest_sha256": "frozen"}
            row = example()
            flat, _ = rates.views(row, [False] * 6)
            rates.write_jsonl(dataset / "flat.jsonl", [flat])
            records = evidence(row)
            rates.write_jsonl(proof / "labels.jsonl", records)
            rates.write_jsonl(proof / "zero_gp_audit.jsonl", [])
            rates.write_jsonl(proof / "validation_sample.jsonl", [{"school": "A", "season": 2024}])
            (proof / "validation_contract.json").write_text("{}")
            (proof / "collection.json").write_text("[]")
            audit.write_json(proof / "report.json", {
                "config_sha256": audit.labels.digest(config_path),
                "outputs": {name: audit.labels.digest(proof / name) for name in ("labels.jsonl", "zero_gp_audit.jsonl")},
                "validation": {"support_met": True, "agreement_met": True}})
            with patch.object(audit, "checked_inventory", return_value=(config, {}, [row], {})), \
                    contextlib.redirect_stdout(io.StringIO()):
                audit.finalize(config_path)
                audit.verify(config_path)
                saved = audit.labels.read_jsonl(out / "overlay/source.jsonl")
                self.assertEqual(len(saved), 1)
                audit.sealed(saved[0])
                self.assertEqual(saved[0]["history"][0]["games_played"], 12)
                records[0]["original_names"] = ["Changed provenance"]
                rates.write_jsonl(proof / "labels.jsonl", records)
                with self.assertRaisesRegex(ValueError, "Participation evidence changed"):
                    audit.verify(config_path)

    def test_missing_or_incomplete_zero_gp_audit_blocks_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            config_path = out / "config.json"
            config_path.write_text("{}")
            (out / "validation_contract.json").write_text("{}")
            rates.write_jsonl(out / "labels.jsonl", evidence(example(), gp=0))
            report = {"config_sha256": audit.labels.digest(config_path),
                      "outputs": {"labels.jsonl": audit.labels.digest(out / "labels.jsonl")},
                      "validation": {"support_met": True, "agreement_met": True}}
            audit.write_json(out / "report.json", report)
            config = {"evidence_dir": str(out)}
            with self.assertRaisesRegex(ValueError, "Missing required zero-GP"):
                audit.audited_evidence(config_path, config)
            rates.write_jsonl(out / "zero_gp_audit.jsonl", [])
            report["outputs"]["zero_gp_audit.jsonl"] = audit.labels.digest(out / "zero_gp_audit.jsonl")
            audit.write_json(out / "report.json", report)
            with self.assertRaisesRegex(ValueError, "cover exactly"):
                audit.audited_evidence(config_path, config)

    def test_alias_audit_is_required_and_must_match_keys_and_raw_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            config_path = out / "config.json"
            config_path.write_text("{}")
            (out / "validation_contract.json").write_text("{}")
            rates.write_jsonl(out / "labels.jsonl", evidence(example()))
            rates.write_jsonl(out / "zero_gp_audit.jsonl", [])
            report = {"config_sha256": audit.labels.digest(config_path),
                      "outputs": {n: audit.labels.digest(out / n) for n in ("labels.jsonl", "zero_gp_audit.jsonl")},
                      "validation": {"support_met": True, "agreement_met": True}}
            config = {"evidence_dir": str(out), "raw_dir": str(out), "name_alias_rule": "exact_composite_name_component_v1",
                      "expected_alias_keys": [["1", "A", 2022]]}
            audit.write_json(out / "report.json", report)
            with self.assertRaisesRegex(ValueError, "Missing required exact-name"):
                audit.audited_evidence(config_path, config)
            rates.write_jsonl(out / "name_alias_audit.jsonl", [])
            report["outputs"]["name_alias_audit.jsonl"] = audit.labels.digest(out / "name_alias_audit.jsonl")
            audit.write_json(out / "report.json", report)
            with self.assertRaisesRegex(ValueError, "declared affected records"):
                audit.audited_evidence(config_path, config)
            record = {"player_id": "1", "school": "A", "season": 2022}
            rates.write_jsonl(out / "name_alias_audit.jsonl", [record])
            report["outputs"]["name_alias_audit.jsonl"] = audit.labels.digest(out / "name_alias_audit.jsonl")
            audit.write_json(out / "report.json", report)

            @contextlib.contextmanager
            def mismatched_replay(config):
                yield []

            with patch.object(audit, "alias_protocol", mismatched_replay), \
                    patch.object(audit.labels, "school_season"), patch.object(audit.labels, "cfbd_games"):
                with self.assertRaisesRegex(ValueError, "does not reproduce"):
                    audit.audited_evidence(config_path, config)

    def test_alias_protocol_restores_helpers_after_exception(self):
        config = {"name_alias_rule": "exact_composite_name_component_v1", "inventory_dir": "inventory",
                  "history_years": [2022, 2023, 2024], "expected_alias_keys": [["1", "A", 2022]]}
        original_parse = audit.labels.parse_any_season
        with patch.object(audit.labels, "read_jsonl", return_value=[]), \
                patch.object(Path, "read_text", return_value='{"records": []}'), \
                patch.object(audit.labels, "school_season", side_effect=ValueError("source failure")) as original:
            with self.assertRaisesRegex(ValueError, "source failure"):
                with audit.alias_protocol(config):
                    audit.labels.school_season({"school": "A", "season": 2022})
            self.assertIs(audit.labels.school_season, original)
            self.assertIs(audit.labels.parse_any_season, original_parse)


if __name__ == "__main__":
    unittest.main()
