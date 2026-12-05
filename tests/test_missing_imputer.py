"""Unit tests for M4 missing_imputer: TRAP-32 Welford scaling & zero-variance guard, TRAP-54 cache invalidation."""

from __future__ import annotations

import math
import unittest

from job_feat_compat.core.compat_ledger import CompatLedger, load_compat_policy
from job_feat_compat.missing_imputer import MissingImputerService
from job_feat_compat.version_bridge import VersionBridgeService
from job_feat_compat.worker_profile import WorkerProfileService


class TestMissingImputer(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = load_compat_policy()
        self.ledger = CompatLedger(":memory:")
        self.bridge = VersionBridgeService(self.ledger)
        self.bridge.seed_default_v1_v2_bridge()
        self.profile_svc = WorkerProfileService(policy=self.policy)
        self.imputer = MissingImputerService(
            ledger=self.ledger,
            policy=self.policy,
            version_bridge=self.bridge,
        )

    def tearDown(self) -> None:
        self.ledger.close()

    def test_trap_32_welford_large_offset_and_zero_variance_guard(self) -> None:
        """TRAP-32: Welford stays accurate under 1e9 offset and guards zero-variance constant features."""
        offset = 1e9
        shifted = [offset + 1.0, offset + 2.0, offset + 3.0, offset + 4.0]
        stats = MissingImputerService.compute_welford_stats("shifted_wage", shifted)
        self.assertAlmostEqual(stats.variance, 1.25, places=6)
        self.assertAlmostEqual(stats.std, math.sqrt(1.25), places=6)
        self.assertFalse(stats.is_zero_variance)

        const_stats = MissingImputerService.compute_welford_stats("const_feat", [6500.0, 6500.0, 6500.0])
        self.assertTrue(const_stats.is_zero_variance)
        self.assertEqual(const_stats.std, 0.0)

        # Fit cohort with constant reliability_score and verify standardization does not divide by zero
        f1 = self.profile_svc.build_pair_frame(
            {"worker_id": "W-C1", "trade": "电工", "city": "suzhou", "expected_monthly_wage": 8000, "years_experience": 3, "reliability_score": 0.9},
            {"job_id": "J-C1", "trade": "电工", "city": "suzhou", "offered_monthly_wage": 8200, "min_years_experience": 2, "commute_distance_km": 10},
        )
        f2 = self.profile_svc.build_pair_frame(
            {"worker_id": "W-C2", "trade": "电工", "city": "suzhou", "expected_monthly_wage": 8400, "years_experience": 5, "reliability_score": 0.9},
            {"job_id": "J-C2", "trade": "电工", "city": "suzhou", "offered_monthly_wage": 8800, "min_years_experience": 2, "commute_distance_km": 10},
        )
        self.imputer.fit_cohort_stats([f1, f2])
        vec = self.imputer.transform_pair(f1, use_cache=False)
        self.assertEqual(vec.standardized_values["reliability_score"], 0.0)
        self.assertIn("reliability_score", vec.zero_variance_guarded_fields)
        self.assertIn("commute_distance_km", vec.zero_variance_guarded_fields)

    def test_trap_54_stale_cache_rejected_on_version_or_config_change(self) -> None:
        """TRAP-54: upgrading bridge version or config digest rejects stale cached feature frames."""
        frame = self.profile_svc.build_pair_frame(
            {"worker_id": "W-CACHE", "trade": "焊工", "city": "suzhou", "expected_monthly_wage": 8800, "years_experience": 4, "reliability_score": 0.9},
            {"job_id": "J-CACHE", "trade": "焊工", "city": "suzhou", "offered_monthly_wage": 9200, "min_years_experience": 2, "commute_distance_km": 9},
        )
        self.imputer.fit_cohort_stats([frame])

        first = self.imputer.transform_pair(frame, use_cache=True)
        self.assertIsNotNone(first.cache_trace)
        self.assertFalse(first.cache_trace.cache_hit)  # type: ignore[union-attr]
        self.assertFalse(first.cache_trace.stale_cache_rejected)  # type: ignore[union-attr]

        second = self.imputer.transform_pair(frame, use_cache=True)
        self.assertTrue(second.cache_trace.cache_hit)  # type: ignore[union-attr]

        # Simulate stale cache still stored with an older digest/version
        third = self.imputer.transform_pair(
            frame,
            bridge_version="bridge-v1-v2-primary:v2.0:v2",
            bridge_config_digest="upgraded_digest_999",
            use_cache=True,
        )
        self.assertFalse(third.cache_trace.cache_hit)  # type: ignore[union-attr]
        self.assertTrue(third.cache_trace.stale_cache_rejected)  # type: ignore[union-attr]
        self.assertNotEqual(third.config_digest, first.config_digest)

    def test_hierarchical_imputation_falls_back_trade_city_to_policy_prior(self) -> None:
        ref = self.profile_svc.build_pair_frame(
            {"worker_id": "W-R1", "trade": "电工", "city": "suzhou", "expected_monthly_wage": 8600, "years_experience": 5, "reliability_score": 0.91},
            {"job_id": "J-R1", "trade": "电工", "city": "suzhou", "offered_monthly_wage": 9000, "min_years_experience": 3, "commute_distance_km": 10},
        )
        self.imputer.fit_cohort_stats([ref])

        cold_same_group = self.profile_svc.build_pair_frame(
            {"worker_id": "W-COLD-SZ", "trade": "电工", "city": "suzhou", "registered_days": 1},
            {"job_id": "J-COLD-SZ", "trade": "电工", "city": "suzhou"},
        )
        vec_same = self.imputer.transform_pair(cold_same_group, use_cache=False)
        self.assertEqual(vec_same.imputation_sources["expected_monthly_wage"], "cohort:electrician::suzhou")
        self.assertAlmostEqual(vec_same.imputed_values["expected_monthly_wage"], 8600.0)

        cold_new_trade = self.profile_svc.build_pair_frame(
            {"worker_id": "W-COLD-FL", "trade": "叉车工", "city": "shenzhen", "registered_days": 1},
            {"job_id": "J-COLD-FL", "trade": "叉车工", "city": "shenzhen"},
        )
        vec_prior = self.imputer.transform_pair(cold_new_trade, use_cache=False)
        self.assertEqual(vec_prior.imputation_sources["expected_monthly_wage"], "prior:forklift")
        self.assertAlmostEqual(vec_prior.imputed_values["expected_monthly_wage"], 6900.0)

    def test_wage_gap_ratio_derived_after_imputation(self) -> None:
        cold = self.profile_svc.build_pair_frame(
            {"worker_id": "W-GAP", "trade": "电工", "city": "suzhou"},
            {"job_id": "J-GAP", "trade": "电工", "city": "suzhou", "offered_monthly_wage": 9020},
        )
        vec = self.imputer.transform_pair(cold, use_cache=False)
        self.assertEqual(vec.imputation_sources["wage_gap_ratio"], "derived_from_imputed_wages")
        self.assertAlmostEqual(vec.imputed_values["wage_gap_ratio"], (9020.0 - 8200.0) / 8200.0, places=5)

    def test_bridge_upgrade_purges_stale_cache_in_sqlite(self) -> None:
        frame = self.profile_svc.build_pair_frame(
            {"worker_id": "W-PURGE", "trade": "装配工", "city": "shenzhen", "expected_monthly_wage": 6000, "years_experience": 2, "reliability_score": 0.8},
            {"job_id": "J-PURGE", "trade": "装配工", "city": "shenzhen", "offered_monthly_wage": 6200, "min_years_experience": 1, "commute_distance_km": 8},
        )
        self.imputer.transform_pair(frame, use_cache=True)
        primary = self.bridge.get_bridge("bridge-v1-v2-primary")
        assert primary is not None
        outcome = self.bridge.register_or_upgrade_bridge(
            bridge_id=primary.bridge_id,
            source_version=primary.source_version,
            target_version=primary.target_version,
            effective_start=primary.effective_start,
            effective_end=primary.effective_end,
            field_mapping=primary.field_mapping,
            transform_rules={"expected_monthly_wage": {"op": "scale", "factor": 1.08}},
            expected_lock_version=primary.lock_version,
        )
        self.assertGreaterEqual(outcome.purged_cache_entries, 1)
        refreshed = self.imputer.transform_pair(frame, use_cache=True)
        self.assertFalse(refreshed.cache_trace.cache_hit)  # type: ignore[union-attr]
        self.assertIn(":v2", refreshed.bridge_version)

    def test_batch_transform_matches_single_transform(self) -> None:
        frames = self.profile_svc.build_batch_frames(
            [
                (
                    {"worker_id": "W-B1", "trade": "电工", "city": "suzhou", "expected_monthly_wage": 8000, "years_experience": 4, "reliability_score": 0.9},
                    {"job_id": "J-B1", "trade": "电工", "city": "suzhou", "offered_monthly_wage": 8500, "min_years_experience": 2, "commute_distance_km": 6},
                ),
                (
                    {"worker_id": "W-B2", "trade": "仓管", "city": "zhengzhou", "expected_monthly_wage": 6000, "years_experience": 2, "reliability_score": 0.82},
                    {"job_id": "J-B2", "trade": "仓管", "city": "zhengzhou", "offered_monthly_wage": 6300, "min_years_experience": 1, "commute_distance_km": 11},
                ),
            ]
        )
        self.imputer.fit_cohort_stats(frames)
        single = [self.imputer.transform_pair(f, use_cache=False) for f in frames]
        batch = self.imputer.transform_batch(frames, use_cache=False)
        for s_vec, b_vec in zip(single, batch):
            self.assertEqual(s_vec.standardized_values, b_vec.standardized_values)
            self.assertEqual(s_vec.imputed_values, b_vec.imputed_values)


if __name__ == "__main__":
    unittest.main()
