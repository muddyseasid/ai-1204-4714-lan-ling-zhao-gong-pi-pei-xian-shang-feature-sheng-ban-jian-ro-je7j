"""Unit tests for M3 leakage_shield: TRAP-42 strict Point-in-Time historical lookup."""

from __future__ import annotations

import unittest

from job_feat_compat.core.compat_ledger import CompatLedger
from job_feat_compat.leakage_shield import LeakageShieldService
from job_feat_compat.worker_profile import WorkerProfileService


class TestLeakageShield(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = CompatLedger(":memory:")
        self.service = LeakageShieldService(self.ledger)
        self.service.ingest_hire_events(
            [
                {
                    "event_id": "EV-1",
                    "worker_id": "W-1001",
                    "job_id": "J-1",
                    "trade": "electrician",
                    "city": "suzhou",
                    "applied_at": "2026-08-10T09:00:00Z",
                    "hired_at": "2026-08-14T12:00:00Z",
                    "outcome": "HIRED",
                    "offered_monthly_wage": 8400.0,
                },
                {
                    "event_id": "EV-2",
                    "worker_id": "W-1001",
                    "job_id": "J-2",
                    "trade": "electrician",
                    "city": "suzhou",
                    "applied_at": "2026-09-25T10:00:00Z",
                    "hired_at": None,
                    "outcome": "REJECTED",
                    "offered_monthly_wage": 8600.0,
                },
                {
                    "event_id": "EV-3-LATE-HIRE",
                    "worker_id": "W-1001",
                    "job_id": "J-3",
                    "trade": "electrician",
                    "city": "suzhou",
                    "applied_at": "2026-10-12T08:00:00Z",
                    "hired_at": "2026-10-18T14:00:00Z",
                    "outcome": "HIRED",
                    "offered_monthly_wage": 9100.0,
                },
                {
                    "event_id": "EV-4-FUTURE",
                    "worker_id": "W-1001",
                    "job_id": "J-4",
                    "trade": "electrician",
                    "city": "suzhou",
                    "applied_at": "2026-10-20T10:00:00Z",
                    "hired_at": "2026-10-22T10:00:00Z",
                    "outcome": "HIRED",
                    "offered_monthly_wage": 9600.0,
                },
            ]
        )

    def tearDown(self) -> None:
        self.ledger.close()

    def test_trap_42_pit_blocks_future_events_and_late_hires(self) -> None:
        """TRAP-42: PIT extraction ignores applications after request_time and hires confirmed after request_time."""
        snap = self.service.extract_pit_features("W-1001", "2026-10-15T10:00:00Z")
        self.assertEqual(snap.pit_apply_count, 3)
        self.assertEqual(snap.pit_hire_count, 1)
        self.assertAlmostEqual(snap.pit_hire_rate or 0.0, 1.0 / 3.0, places=5)
        self.assertEqual(snap.blocked_future_events, 1)
        self.assertEqual(snap.blocked_future_outcomes, 1)

    def test_mutating_future_logs_never_changes_current_pit_snapshot(self) -> None:
        """TRAP-42: inserting or editing future hire outcomes preserves exact current PIT features."""
        audit = self.service.verify_future_mutation_invariance(
            "W-1001",
            "2026-10-15T10:00:00Z",
            [
                {
                    "event_id": "EV-5-FUTURE-BURST",
                    "worker_id": "W-1001",
                    "job_id": "J-99",
                    "trade": "electrician",
                    "city": "suzhou",
                    "applied_at": "2026-10-16T00:00:01Z",
                    "hired_at": "2026-10-16T01:00:00Z",
                    "outcome": "HIRED",
                    "offered_monthly_wage": 15000.0,
                },
                {
                    "event_id": "EV-3-LATE-HIRE",
                    "worker_id": "W-1001",
                    "job_id": "J-3",
                    "trade": "electrician",
                    "city": "suzhou",
                    "applied_at": "2026-10-12T08:00:00Z",
                    "hired_at": "2026-10-19T09:00:00Z",
                    "outcome": "HIRED",
                    "offered_monthly_wage": 9100.0,
                },
            ],
        )
        self.assertTrue(audit.invariant_preserved)
        self.assertEqual(audit.diff_fields, ())
        self.assertEqual(audit.mutated_snapshot.blocked_future_events, 2)

    def test_later_request_time_sees_previously_future_hires(self) -> None:
        later = self.service.extract_pit_features("W-1001", "2026-10-25T10:00:00Z")
        self.assertEqual(later.pit_apply_count, 4)
        self.assertEqual(later.pit_hire_count, 3)
        self.assertAlmostEqual(later.pit_hire_rate or 0.0, 0.75, places=5)
        self.assertEqual(later.blocked_future_events, 0)
        self.assertEqual(later.blocked_future_outcomes, 0)

    def test_cold_start_worker_without_events_returns_none_rate(self) -> None:
        snap = self.service.extract_pit_features("W-BRAND-NEW", "2026-10-15T10:00:00Z")
        self.assertEqual(snap.pit_apply_count, 0)
        self.assertEqual(snap.pit_hire_count, 0)
        self.assertIsNone(snap.pit_hire_rate)
        self.assertFalse(snap.has_sufficient_history)

    def test_lookback_window_excludes_ancient_events(self) -> None:
        self.service.ingest_hire_events(
            [
                {
                    "event_id": "EV-ANCIENT",
                    "worker_id": "W-OLD",
                    "job_id": "J-OLD",
                    "trade": "welder",
                    "city": "suzhou",
                    "applied_at": "2024-01-01T00:00:00Z",
                    "hired_at": "2024-01-05T00:00:00Z",
                    "outcome": "HIRED",
                    "offered_monthly_wage": 7000.0,
                }
            ]
        )
        snap = self.service.extract_pit_features("W-OLD", "2026-10-15T10:00:00Z")
        self.assertEqual(snap.pit_apply_count, 0)

    def test_batch_extraction_from_worker_profiles(self) -> None:
        profile_svc = WorkerProfileService()
        w1 = profile_svc.parse_worker({"worker_id": "W-1001", "trade": "电工"}, request_time="2026-10-15T10:00:00Z")
        w2 = profile_svc.parse_worker({"worker_id": "W-NEW", "trade": "普工"}, request_time="2026-10-15T10:00:00Z")
        batch = self.service.extract_batch_pit_features([w1, w2])
        self.assertEqual(len(batch), 2)
        self.assertEqual(batch["W-1001@2026-10-15T10:00:00Z"].pit_hire_count, 1)
        self.assertIsNone(batch["W-NEW@2026-10-15T10:00:00Z"].pit_hire_rate)


if __name__ == "__main__":
    unittest.main()
