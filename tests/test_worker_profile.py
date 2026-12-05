"""Unit tests for M1 worker_profile: parsing, anomaly isolation, and vectorization."""

from __future__ import annotations

import math
import unittest

from job_feat_compat.core.compat_ledger import load_compat_policy
from job_feat_compat.worker_profile import (
    CANONICAL_CERTS,
    CANONICAL_TRADES,
    WorkerProfileService,
)


class TestWorkerProfile(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = load_compat_policy()
        self.service = WorkerProfileService(policy=self.policy)

    def test_parse_chinese_aliases_and_vectors(self) -> None:
        worker = self.service.parse_worker(
            {
                "worker_id": "W-01",
                "trade": "维修电工",
                "city": "Suzhou",
                "certifications": "低压电工证,高压电工证",
                "expected_monthly_wage": 8600,
                "years_experience": 5,
                "reliability_score": 0.92,
                "shift_preference": "白班",
                "max_commute_km": 16,
                "registered_days": 90,
            }
        )
        self.assertEqual(worker.trade, "electrician")
        self.assertEqual(worker.city, "suzhou")
        self.assertEqual(worker.shift_preference, "day")
        self.assertEqual(
            worker.certifications,
            ("high_voltage_electrician", "low_voltage_electrician"),
        )
        self.assertEqual(len(worker.trade_vector), len(CANONICAL_TRADES))
        self.assertEqual(sum(worker.trade_vector), 1.0)
        self.assertEqual(len(worker.cert_vector), len(CANONICAL_CERTS))
        self.assertEqual(sum(worker.cert_vector), 2.0)
        self.assertFalse(worker.is_cold_start)

    def test_hourly_wage_conversion_for_worker_and_job(self) -> None:
        frame = self.service.build_pair_frame(
            {
                "worker_id": "W-02",
                "trade": "仓管",
                "city": "zhengzhou",
                "expected_hourly_wage": 30.0,
                "years_experience": 2.0,
                "reliability_score": 0.85,
                "max_commute_km": 15.0,
                "registered_days": 30,
            },
            {
                "job_id": "J-02",
                "title": "航空港分拣员",
                "trade": "分拣员",
                "city": "zhengzhou",
                "offered_hourly_wage": 32.0,
                "min_years_experience": 1.0,
                "commute_distance_km": 8.0,
            },
        )
        self.assertAlmostEqual(frame.worker.expected_monthly_wage or 0.0, 6240.0)
        self.assertAlmostEqual(frame.job.offered_monthly_wage or 0.0, 6656.0)
        self.assertEqual(frame.trade_similarity, 1.0)
        self.assertEqual(frame.city_match, 1.0)
        self.assertAlmostEqual(frame.wage_gap_ratio or 0.0, (6656.0 - 6240.0) / 6240.0, places=4)

    def test_anomaly_isolation_handles_nan_negative_and_bad_string(self) -> None:
        worker = self.service.parse_worker(
            {
                "worker_id": "W-BAD",
                "trade": "未知工种",
                "city": "shenzhen",
                "expected_monthly_wage": -1200,
                "years_experience": "invalid_num",
                "reliability_score": math.nan,
                "max_commute_km": 10.0,
            }
        )
        self.assertEqual(worker.trade, "general_labor")
        self.assertIsNone(worker.expected_monthly_wage)
        self.assertIsNone(worker.years_experience)
        self.assertIsNone(worker.reliability_score)
        self.assertTrue(worker.is_cold_start)
        codes = {flag.code for flag in worker.anomalies}
        self.assertIn("UNKNOWN_TRADE", codes)
        self.assertIn("OUT_OF_BOUNDS", codes)
        self.assertIn("NON_NUMERIC", codes)
        self.assertIn("NON_FINITE", codes)

    def test_cert_coverage_and_trade_affinity_scoring(self) -> None:
        frame = self.service.build_pair_frame(
            {
                "worker_id": "W-03",
                "trade": "叉车工",
                "city": "shenzhen",
                "certifications": ["forklift_n1"],
                "expected_monthly_wage": 6800,
                "years_experience": 3.0,
                "reliability_score": 0.88,
                "shift_preference": "白班",
                "max_commute_km": 12.0,
                "registered_days": 50,
            },
            {
                "job_id": "J-03",
                "trade": "仓管",
                "city": "shenzhen",
                "required_certs": ["forklift_n1", "health_card"],
                "offered_monthly_wage": 7000,
                "min_years_experience": 2.0,
                "shift_type": "夜班",
                "commute_distance_km": 9.0,
            },
        )
        self.assertAlmostEqual(frame.trade_similarity, 0.65)
        self.assertAlmostEqual(frame.cert_coverage, 0.5)
        self.assertAlmostEqual(frame.shift_match, 0.2)

    def test_cold_start_detection_and_batch_health_summary(self) -> None:
        pairs = [
            (
                {"worker_id": "W-NEW", "trade": "装配工", "city": "shenzhen", "registered_days": 1},
                {"job_id": "J-NEW", "trade": "装配工", "city": "shenzhen"},
            ),
            (
                {
                    "worker_id": "W-OLD",
                    "trade": "焊工",
                    "city": "suzhou",
                    "expected_monthly_wage": 8500,
                    "years_experience": 4.0,
                    "reliability_score": 0.90,
                    "max_commute_km": 15.0,
                    "registered_days": 100,
                },
                {
                    "job_id": "J-OLD",
                    "trade": "焊工",
                    "city": "suzhou",
                    "offered_monthly_wage": 9000,
                    "min_years_experience": 2.0,
                    "commute_distance_km": 7.0,
                },
            ),
        ]
        frames = self.service.build_batch_frames(pairs)
        summary = self.service.summarize_frame_health(frames)
        self.assertEqual(summary["pair_count"], 2)
        self.assertEqual(summary["cold_start_workers"], 1)
        self.assertEqual(summary["cold_start_jobs"], 1)
        self.assertGreater(summary["max_missing_ratio"], 0.8)

    def test_empty_health_summary_is_safe(self) -> None:
        summary = self.service.summarize_frame_health([])
        self.assertEqual(summary["pair_count"], 0)
        self.assertEqual(summary["avg_missing_ratio"], 0.0)


if __name__ == "__main__":
    unittest.main()
