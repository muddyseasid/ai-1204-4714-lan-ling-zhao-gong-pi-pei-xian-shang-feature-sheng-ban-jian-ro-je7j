"""Unit tests for M6 degrade_switch: auto degrade tiers, regional floor, and TRAP-26 optimistic lock."""

from __future__ import annotations

import unittest

from job_feat_compat.core.compat_ledger import CompatLedger, OptimisticLockError, load_compat_policy
from job_feat_compat.degrade_switch import (
    MODE_FULL_MODEL,
    MODE_REGIONAL_FLOOR,
    MODE_SKILL_RULE,
    DegradeSwitchService,
)
from job_feat_compat.match_predictor import MatchPredictorService
from job_feat_compat.missing_imputer import MissingImputerService
from job_feat_compat.version_bridge import VersionBridgeService
from job_feat_compat.worker_profile import WorkerProfileService


class TestDegradeSwitch(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = load_compat_policy()
        self.ledger = CompatLedger(":memory:")
        self.bridge = VersionBridgeService(self.ledger)
        self.bridge.seed_default_v1_v2_bridge()
        self.profile = WorkerProfileService(policy=self.policy)
        self.imputer = MissingImputerService(self.ledger, self.policy, self.bridge)
        self.predictor = MatchPredictorService(policy=self.policy)
        self.service = DegradeSwitchService(self.ledger, policy=self.policy)

    def tearDown(self) -> None:
        self.ledger.close()

    def _run_case(self, pairs: list[tuple[dict, dict]], *, source_available: bool = True, scope: str = "global"):
        frames = self.profile.build_batch_frames(pairs)
        vectors = self.imputer.transform_batch(frames, use_cache=False)
        preds = self.predictor.score_batch(vectors)
        return self.service.evaluate_and_route(
            frames=frames,
            vectors=vectors,
            predictions=preds,
            source_available=source_available,
            scope_key=scope,
        )

    def test_healthy_stream_uses_full_model_mode(self) -> None:
        sheet = self._run_case(
            [
                (
                    {"worker_id": "W-1", "trade": "电工", "city": "suzhou", "certifications": ["低压电工证"], "expected_monthly_wage": 8200, "years_experience": 5, "reliability_score": 0.92, "max_commute_km": 15, "registered_days": 90},
                    {"job_id": "J-1", "title": "值班电工", "trade": "电工", "city": "suzhou", "required_certs": ["低压电工证"], "offered_monthly_wage": 8600, "min_years_experience": 3, "commute_distance_km": 7},
                )
            ]
        )
        self.assertEqual(sheet.active_mode, MODE_FULL_MODEL)
        self.assertEqual(len(sheet.recommendations), 1)
        self.assertEqual(sheet.recommendations[0].route_source, MODE_FULL_MODEL)

    def test_moderate_missing_ratio_degrades_to_skill_rule_fallback(self) -> None:
        sheet = self._run_case(
            [
                (
                    {"worker_id": "W-M1", "trade": "电工", "city": "suzhou", "certifications": ["低压电工证"], "expected_monthly_wage": None, "years_experience": None, "reliability_score": None},
                    {"job_id": "J-M1", "title": "值班电工", "trade": "电工", "city": "suzhou", "required_certs": ["低压电工证"], "offered_monthly_wage": 8600, "min_years_experience": 2, "commute_distance_km": 8},
                )
            ],
            scope="moderate-missing",
        )
        self.assertEqual(sheet.active_mode, MODE_SKILL_RULE)
        self.assertEqual(sheet.recommendations[0].route_source, MODE_SKILL_RULE)
        persisted = self.service.get_state("moderate-missing")
        self.assertEqual(persisted.active_mode, MODE_SKILL_RULE)

    def test_severe_missing_or_source_outage_degrades_to_regional_urgent_floor(self) -> None:
        sheet = self._run_case(
            [
                (
                    {"worker_id": "W-COLD", "trade": "装配工", "city": "shenzhen", "registered_days": 1},
                    {"job_id": "J-COLD", "title": "冷启产线", "trade": "装配工", "city": "shenzhen"},
                )
            ],
            source_available=False,
            scope="outage-scope",
        )
        self.assertEqual(sheet.active_mode, MODE_REGIONAL_FLOOR)
        self.assertGreaterEqual(len(sheet.recommendations), 2)
        self.assertTrue(all(item.route_source == MODE_REGIONAL_FLOOR for item in sheet.recommendations))
        self.assertTrue(all(item.job_id.startswith("URG-SZ-") for item in sheet.recommendations))

    def test_trap_26_switch_optimistic_lock_rejects_stale_toggle(self) -> None:
        """TRAP-26: manual degrade switch toggle enforces optimistic lock version check."""
        initial = self.service.get_state("ops-scope")
        self.assertEqual(initial.lock_version, 1)

        updated = self.service.toggle_switch(
            target_mode=MODE_SKILL_RULE,
            reason="manual_incident_mitigation",
            expected_lock_version=1,
            scope_key="ops-scope",
        )
        self.assertEqual(updated.lock_version, 2)
        self.assertEqual(updated.active_mode, MODE_SKILL_RULE)

        with self.assertRaises(OptimisticLockError) as ctx:
            self.service.toggle_switch(
                target_mode=MODE_REGIONAL_FLOOR,
                reason="stale_operator_write",
                expected_lock_version=1,
                scope_key="ops-scope",
            )
        self.assertEqual(ctx.exception.expected_version, 1)
        self.assertEqual(ctx.exception.actual_version, 2)

    def test_manual_override_persists_until_explicitly_cleared(self) -> None:
        state = self.service.get_state("override-scope")
        locked = self.service.toggle_switch(
            target_mode=MODE_REGIONAL_FLOOR,
            reason="maintenance_window",
            expected_lock_version=state.lock_version,
            scope_key="override-scope",
        )
        sheet = self._run_case(
            [
                (
                    {"worker_id": "W-OK", "trade": "电工", "city": "suzhou", "expected_monthly_wage": 8000, "years_experience": 4, "reliability_score": 0.9, "registered_days": 80},
                    {"job_id": "J-OK", "title": "电工", "trade": "电工", "city": "suzhou", "offered_monthly_wage": 8400, "min_years_experience": 2, "commute_distance_km": 6},
                )
            ],
            scope="override-scope",
        )
        self.assertEqual(sheet.active_mode, MODE_REGIONAL_FLOOR)

        cleared = self.service.clear_manual_override(
            expected_lock_version=locked.lock_version,
            scope_key="override-scope",
        )
        self.assertFalse(cleared.manual_override)
        self.assertEqual(cleared.active_mode, MODE_FULL_MODEL)

    def test_invalid_mode_toggle_raises_value_error(self) -> None:
        state = self.service.get_state("bad-mode")
        with self.assertRaises(ValueError):
            self.service.toggle_switch(
                target_mode="INVALID_MODE",
                reason="test",
                expected_lock_version=state.lock_version,
                scope_key="bad-mode",
            )


if __name__ == "__main__":
    unittest.main()
