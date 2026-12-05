"""End-to-end tests covering CLI, HTTP dispatch, dirty degradation, version propagation, and counterexamples."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from job_feat_compat.cli import CompatRuntime, load_json_file, main as cli_main, project_root_dir
from job_feat_compat.degrade_switch import MODE_FULL_MODEL, MODE_REGIONAL_FLOOR, MODE_SKILL_RULE
from job_feat_compat.missing_imputer import MissingImputerService
from job_feat_compat.parity_report import STATE_EMPTY_POSITIVE
from job_feat_compat.server import dispatch_request


class TestEndToEndCompatEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "e2e_compat.sqlite3"
        self.sample_dir = project_root_dir() / "sample_data"
        self.baseline = load_json_file(self.sample_dir / "baseline_v1_v2_frames.json")
        self.dirty = load_json_file(self.sample_dir / "dirty_degraded_frames.json")
        self.upgrade_pack = load_json_file(self.sample_dir / "schema_upgrade_pack.json")

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def _run_cli(self, argv: list[str]) -> tuple[int, dict]:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["--db", str(self.db_path), *argv])
        output = json.loads(buf.getvalue()) if buf.getvalue().strip() else {}
        return code, output

    def test_cli_demo_and_degraded_and_parity_commands(self) -> None:
        code, demo_out = self._run_cli(["demo"])
        self.assertEqual(code, 0)
        self.assertTrue(demo_out["batch_invariance"]["invariant"])
        self.assertEqual(demo_out["routed_sheet"]["active_mode"], MODE_FULL_MODEL)
        self.assertEqual(demo_out["parity_receipt"]["parity_status"], "PASS")
        self.assertAlmostEqual(demo_out["parity_receipt"]["max_score_drift"], 0.0, places=5)

        code_deg, deg_out = self._run_cli(["degraded"])
        self.assertEqual(code_deg, 0)
        self.assertIn(
            deg_out["routed_sheet"]["active_mode"],
            (MODE_SKILL_RULE, MODE_REGIONAL_FLOOR),
        )
        self.assertEqual(
            deg_out["parity_receipt"]["safe_metrics"]["empty_state_code"],
            STATE_EMPTY_POSITIVE,
        )

        code_list, list_out = self._run_cli(["parity", "--list"])
        self.assertEqual(code_list, 0)
        self.assertGreaterEqual(len(list_out["receipts"]), 2)

    def test_cross_module_version_propagation_and_cache_invalidation(self) -> None:
        runtime = CompatRuntime(db_path=self.db_path)
        runtime.bootstrap_defaults(self.sample_dir)
        try:
            first = runtime.run_dual_version_pipeline(self.baseline, scope_key="prop")
            self.assertTrue(all(not t["cache_hit"] for t in first["cache_traces"]))

            second = runtime.run_dual_version_pipeline(self.baseline, scope_key="prop")
            self.assertTrue(all(t["cache_hit"] for t in second["cache_traces"]))

            # Upgrade bridge version in SQLite -> purges stale cache and propagates new version & digest
            patch = self.upgrade_pack["upgrade_v21_patch"]
            outcome = runtime.version_bridge.register_or_upgrade_bridge(
                bridge_id=patch["bridge_id"],
                source_version=patch["source_version"],
                target_version=patch["target_version"],
                effective_start=patch["effective_start"],
                effective_end=patch["effective_end"],
                field_mapping=patch["field_mapping"],
                transform_rules=patch["transform_rules"],
                expected_lock_version=1,
            )
            self.assertFalse(outcome.has_conflict)
            self.assertEqual(outcome.bridge.lock_version, 2)
            self.assertGreaterEqual(outcome.purged_cache_entries, 1)

            third = runtime.run_dual_version_pipeline(self.baseline, scope_key="prop")
            self.assertTrue(all(not t["cache_hit"] for t in third["cache_traces"]))
            self.assertNotEqual(third["config_digest"], first["config_digest"])
            self.assertEqual(third["parity_receipt"]["config_digest"], third["config_digest"])
            self.assertIn(":v2", third["routed_sheet"]["bridge_version"])
        finally:
            runtime.ledger.close()

    def test_http_dispatch_all_routes_and_optimistic_lock_conflicts(self) -> None:
        runtime = CompatRuntime(db_path=self.db_path)
        runtime.bootstrap_defaults(self.sample_dir)
        try:
            status, health = dispatch_request("GET", "/healthz", runtime=runtime)
            self.assertEqual(status, 200)
            self.assertEqual(health["status"], "ok")

            status, routes = dispatch_request("GET", "/routes", runtime=runtime)
            self.assertEqual(status, 200)
            self.assertGreaterEqual(len(routes["routes"]), 8)

            status, bridges = dispatch_request("GET", "/api/bridges", runtime=runtime)
            self.assertEqual(status, 200)
            self.assertEqual(len(bridges["bridges"]), 1)

            # Overlapping window returns HTTP 409 CONFLICT (TRAP-25)
            overlap_body = json.dumps(
                {**self.upgrade_pack["overlapping_conflict_bridge"], "expected_lock_version": 0}
            ).encode("utf-8")
            status, overlap_resp = dispatch_request("POST", "/api/bridges/upgrade", overlap_body, runtime=runtime)
            self.assertEqual(status, 409)
            self.assertTrue(overlap_resp["has_conflict"])

            # Toggle degrade switch via HTTP and verify stale lock returns HTTP 409 (TRAP-26)
            status, state_before = dispatch_request("GET", "/api/degrade?scope=http-test", runtime=runtime)
            self.assertEqual(status, 200)
            toggle_ok = json.dumps(
                {
                    "scope_key": "http-test",
                    "target_mode": MODE_REGIONAL_FLOOR,
                    "reason": "http_drill",
                    "expected_lock_version": state_before["lock_version"],
                }
            ).encode("utf-8")
            status, toggled = dispatch_request("POST", "/api/degrade/toggle", toggle_ok, runtime=runtime)
            self.assertEqual(status, 200)
            self.assertEqual(toggled["active_mode"], MODE_REGIONAL_FLOOR)

            status, stale_resp = dispatch_request("POST", "/api/degrade/toggle", toggle_ok, runtime=runtime)
            self.assertEqual(status, 409)
            self.assertEqual(stale_resp["error"], "OptimisticLockError")

            # Run /api/match and /api/parity and list /api/parity/receipts
            match_body = json.dumps({"dataset": self.dirty, "scope_key": "http-dirty"}).encode("utf-8")
            status, match_resp = dispatch_request("POST", "/api/match", match_body, runtime=runtime)
            self.assertEqual(status, 200)
            self.assertGreater(len(match_resp["routed_sheet"]["recommendations"]), 0)

            parity_body = json.dumps({"dataset": self.baseline, "receipt_id": "RCPT-HTTP-01"}).encode("utf-8")
            status, parity_resp = dispatch_request("POST", "/api/parity", parity_body, runtime=runtime)
            self.assertEqual(status, 200)
            self.assertEqual(parity_resp["receipt_id"], "RCPT-HTTP-01")

            status, list_resp = dispatch_request("GET", "/api/parity/receipts?limit=5", runtime=runtime)
            self.assertEqual(status, 200)
            self.assertTrue(any(r["receipt_id"] == "RCPT-HTTP-01" for r in list_resp["receipts"]))
        finally:
            runtime.ledger.close()

    def test_anti_naive_counterexamples_welford_and_pit_leakage(self) -> None:
        # Counterexample 1 (TRAP-32): naive E[X^2]-E[X]^2 suffers catastrophic cancellation on 1e9+x
        huge_offset_wages = [1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0, 1e9 + 4.0]
        mean_naive = sum(huge_offset_wages) / len(huge_offset_wages)
        naive_var = sum(x * x for x in huge_offset_wages) / len(huge_offset_wages) - mean_naive * mean_naive
        welford_stats = MissingImputerService.compute_welford_stats("huge_offset_wage", huge_offset_wages)
        self.assertGreater(abs(naive_var - 1.25), 1.0)
        self.assertLess(abs(welford_stats.variance - 1.25), 1e-6)

        # Counterexample 2 (TRAP-42): naive unguarded hire rate includes future hires vs PIT guard
        runtime = CompatRuntime(db_path=self.db_path)
        runtime.bootstrap_defaults(self.sample_dir)
        try:
            events = runtime.ledger.fetch_worker_events("W-1001")
            naive_rate = sum(1 for e in events if e["outcome"] == "HIRED") / len(events)
            pit_snap = runtime.leakage_shield.extract_pit_features("W-1001", "2026-10-15T10:00:00Z")
            self.assertAlmostEqual(naive_rate, 0.75)
            self.assertAlmostEqual(pit_snap.pit_hire_rate or 0.0, 1.0 / 3.0, places=5)
            self.assertGreater(naive_rate - (pit_snap.pit_hire_rate or 0.0), 0.40)
        finally:
            runtime.ledger.close()

    def test_cli_upgrade_bridge_and_toggle_degrade_persist_across_invocations(self) -> None:
        code, up_out = self._run_cli(["upgrade-bridge", "--wage-factor", "1.06", "--expected-lock", "1"])
        self.assertEqual(code, 0)
        self.assertEqual(up_out["bridge"]["lock_version"], 2)

        code_toggle, tog_out = self._run_cli(
            ["toggle-degrade", "--mode", MODE_SKILL_RULE, "--expected-lock", "1", "--scope", "global"]
        )
        self.assertEqual(code_toggle, 0)
        self.assertEqual(tog_out["active_mode"], MODE_SKILL_RULE)
        self.assertEqual(tog_out["lock_version"], 2)

        code_match, match_out = self._run_cli(["match", "--source-offline"])
        self.assertEqual(code_match, 0)
        self.assertEqual(match_out["routed_sheet"]["active_mode"], MODE_REGIONAL_FLOOR)


if __name__ == "__main__":
    unittest.main()
