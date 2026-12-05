"""Unit tests for M2 version_bridge: TRAP-25 window overlaps, TRAP-26 optimistic locking, and v1/v2 bridging."""

from __future__ import annotations

import unittest

from job_feat_compat.core.compat_ledger import CompatLedger, OptimisticLockError
from job_feat_compat.version_bridge import VersionBridgeService


class TestVersionBridge(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = CompatLedger(":memory:")
        self.service = VersionBridgeService(self.ledger)
        self.primary = self.service.seed_default_v1_v2_bridge()

    def tearDown(self) -> None:
        self.ledger.close()

    def test_trap_25_effective_window_overlap_marked_conflict(self) -> None:
        """TRAP-25: overlapping effective window for the same version pair is detected and marked CONFLICT."""
        outcome = self.service.register_or_upgrade_bridge(
            bridge_id="bridge-v1-v2-overlap",
            source_version="v1.0",
            target_version="v2.0",
            effective_start="2026-06-01T00:00:00Z",
            effective_end="2026-12-01T00:00:00Z",
            field_mapping={"uid": "worker_id"},
            transform_rules={},
            expected_lock_version=0,
        )
        self.assertTrue(outcome.has_conflict)
        self.assertEqual(outcome.bridge.status, "CONFLICT")
        self.assertEqual(len(outcome.conflicts), 1)
        self.assertEqual(outcome.conflicts[0].existing_bridge_id, self.primary.bridge_id)
        self.assertIn("overlaps", outcome.bridge.conflict_note)

    def test_adjacent_non_overlapping_window_is_active(self) -> None:
        outcome = self.service.register_or_upgrade_bridge(
            bridge_id="bridge-v1-v2-next-year",
            source_version="v1.0",
            target_version="v2.0",
            effective_start="2027-01-01T00:00:00Z",
            effective_end="2028-01-01T00:00:00Z",
            field_mapping={"uid": "worker_id"},
            transform_rules={},
            expected_lock_version=0,
        )
        self.assertFalse(outcome.has_conflict)
        self.assertEqual(outcome.bridge.status, "ACTIVE")

    def test_trap_26_bridge_optimistic_lock_rejects_stale_update(self) -> None:
        """TRAP-26: optimistic lock rejects stale lock_version updates to prevent lost updates."""
        first_upgrade = self.service.register_or_upgrade_bridge(
            bridge_id=self.primary.bridge_id,
            source_version="v1.0",
            target_version="v2.0",
            effective_start=self.primary.effective_start,
            effective_end=self.primary.effective_end,
            field_mapping=self.primary.field_mapping,
            transform_rules={"expected_monthly_wage": {"op": "scale", "factor": 1.05}},
            expected_lock_version=1,
        )
        self.assertEqual(first_upgrade.bridge.lock_version, 2)

        with self.assertRaises(OptimisticLockError) as ctx:
            self.service.register_or_upgrade_bridge(
                bridge_id=self.primary.bridge_id,
                source_version="v1.0",
                target_version="v2.0",
                effective_start=self.primary.effective_start,
                effective_end=self.primary.effective_end,
                field_mapping=self.primary.field_mapping,
                transform_rules={"expected_monthly_wage": {"op": "scale", "factor": 0.90}},
                expected_lock_version=1,
            )
        self.assertEqual(ctx.exception.expected_version, 1)
        self.assertEqual(ctx.exception.actual_version, 2)

    def test_forward_v1_to_v2_renames_and_converts_percent_and_hourly(self) -> None:
        bridged = self.service.bridge_v1_to_v2(
            {
                "uid": "W-900",
                "job_type": "仓管",
                "region_code": "zhengzhou",
                "hourly_wage": 30.0,
                "attendance_rate": 92,
                "work_years": 3.0,
            }
        )
        payload = bridged.mapped_payload
        self.assertEqual(payload["worker_id"], "W-900")
        self.assertEqual(payload["trade"], "仓管")
        self.assertEqual(payload["city"], "zhengzhou")
        self.assertAlmostEqual(payload["expected_monthly_wage"], 6240.0)
        self.assertAlmostEqual(payload["reliability_score"], 0.92)
        self.assertEqual(payload["schema_version"], "v2.0")

    def test_backward_v2_to_v1_reverses_field_names(self) -> None:
        downgraded = self.service.bridge_v2_to_v1(
            {
                "worker_id": "W-901",
                "trade": "electrician",
                "city": "suzhou",
                "expected_monthly_wage": 8400.0,
                "years_experience": 5.0,
            }
        )
        payload = downgraded.mapped_payload
        self.assertEqual(payload["uid"], "W-901")
        self.assertEqual(payload["job_type"], "electrician")
        self.assertEqual(payload["salary_expect_cny"], 8400.0)
        self.assertEqual(payload["schema_version"], "v1.0")

    def test_invalid_window_order_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            self.service.register_or_upgrade_bridge(
                bridge_id="bridge-invalid-window",
                source_version="v1.0",
                target_version="v2.0",
                effective_start="2026-12-01T00:00:00Z",
                effective_end="2026-06-01T00:00:00Z",
                field_mapping={"uid": "worker_id"},
                expected_lock_version=0,
            )


if __name__ == "__main__":
    unittest.main()
