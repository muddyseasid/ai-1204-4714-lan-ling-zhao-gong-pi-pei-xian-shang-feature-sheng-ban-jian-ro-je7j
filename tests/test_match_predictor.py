"""Unit tests for M5 match_predictor: TRAP-44 temperature scaling & OOD gating, TRAP-53 batch invariance."""

from __future__ import annotations

import unittest

from job_feat_compat.core.compat_ledger import load_compat_policy
from job_feat_compat.match_predictor import MatchPredictorService
from job_feat_compat.missing_imputer.contracts import ImputedFeatureVector


def make_vector(
    pair_id: str,
    *,
    trade_sim: float = 1.0,
    cert_cov: float = 1.0,
    shift_match: float = 1.0,
    city_match: float = 1.0,
    expected_wage: float = 8000.0,
    offered_wage: float = 8500.0,
    commute_km: float = 8.0,
    z_wage: float = 0.2,
    missing_ratio: float = 0.0,
    anomaly_count: int = 0,
) -> ImputedFeatureVector:
    worker_id, job_id = pair_id.split("::")
    gap = (offered_wage - expected_wage) / max(expected_wage, 1.0)
    return ImputedFeatureVector(
        pair_id=pair_id,
        worker_id=worker_id,
        job_id=job_id,
        trade="electrician",
        city="suzhou",
        bridge_version="bridge-v1-v2-primary:v2.0:v1",
        config_digest="abc123def456",
        imputed_values={
            "expected_monthly_wage": expected_wage,
            "offered_monthly_wage": offered_wage,
            "years_experience": 5.0,
            "min_years_experience": 2.0,
            "reliability_score": 0.92,
            "commute_distance_km": commute_km,
            "wage_gap_ratio": gap,
            "pit_hire_rate": 0.50,
        },
        standardized_values={
            "expected_monthly_wage": z_wage,
            "offered_monthly_wage": z_wage,
            "years_experience": 0.4,
            "min_years_experience": -0.2,
            "reliability_score": 0.5,
            "commute_distance_km": -0.3,
            "wage_gap_ratio": 0.1,
            "pit_hire_rate": 0.3,
        },
        imputed_fields=(),
        imputation_sources={},
        zero_variance_guarded_fields=(),
        missing_ratio=missing_ratio,
        trade_similarity=trade_sim,
        cert_coverage=cert_cov,
        shift_match=shift_match,
        city_match=city_match,
        pit_apply_count=3,
        blocked_future_events=0,
        anomaly_count=anomaly_count,
    )


class TestMatchPredictor(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = load_compat_policy()
        self.service = MatchPredictorService(policy=self.policy)

    def test_trap_44_temperature_scaling_ece_and_ood_rejection(self) -> None:
        """TRAP-44: temperature scaling lowers ECE on overconfident logits and rejects OOD extreme requests."""
        overconfident_logits = [3.6, 3.2, 2.9, 2.5, -3.4, -2.8, -2.4, -3.1, 2.7, -2.6]
        labels = [1, 1, 0, 1, 0, 0, 1, 0, 1, 0]
        metrics = self.service.evaluate_calibration_ece(overconfident_logits, labels, temperature=2.2)
        self.assertLess(metrics.calibrated_ece, metrics.raw_ece)
        self.assertGreater(metrics.ece_reduction, 0.0)

        ood_vec = make_vector(
            "W-OOD::J-OOD",
            offered_wage=33000.0,
            commute_km=140.0,
            z_wage=5.8,
        )
        pred = self.service.score_single(ood_vec)
        self.assertTrue(pred.ood_rejected)
        self.assertGreaterEqual(len(pred.ood_reasons), 3)
        self.assertLessEqual(pred.calibrated_probability, self.service.calibration_config.min_confidence_for_model)

    def test_trap_53_single_vs_batch_inference_invariance(self) -> None:
        """TRAP-53: single-candidate inference equals batch and reversed-batch scores and ranking."""
        vectors = [
            make_vector("W-1::J-1", trade_sim=1.0, cert_cov=1.0, offered_wage=9000.0),
            make_vector("W-2::J-2", trade_sim=0.65, cert_cov=0.5, offered_wage=7200.0),
            make_vector("W-3::J-3", trade_sim=0.15, cert_cov=0.0, city_match=0.0, commute_km=42.0),
            make_vector("W-4::J-4", trade_sim=1.0, cert_cov=1.0, offered_wage=9000.0),
            make_vector("W-5::J-5", offered_wage=31500.0, commute_km=130.0),
        ]
        check = self.service.verify_batch_invariance(vectors)
        self.assertTrue(check.invariant)
        self.assertTrue(check.order_consistent)
        self.assertEqual(check.max_abs_diff, 0.0)
        self.assertEqual(check.mismatched_pairs, ())

    def test_strong_match_scores_higher_than_mismatched_pair(self) -> None:
        strong = self.service.score_single(
            make_vector("W-S::J-S", trade_sim=1.0, cert_cov=1.0, city_match=1.0, commute_km=5.0)
        )
        weak = self.service.score_single(
            make_vector("W-W::J-W", trade_sim=0.15, cert_cov=0.0, city_match=0.0, commute_km=45.0)
        )
        self.assertFalse(strong.ood_rejected)
        self.assertGreater(strong.calibrated_probability, weak.calibrated_probability)
        self.assertLess(strong.calibrated_probability, strong.raw_probability)

    def test_ranking_places_ood_candidates_below_in_distribution_candidates(self) -> None:
        in_dist = make_vector("W-IN::J-IN", trade_sim=0.5, cert_cov=0.5, commute_km=25.0)
        ood = make_vector("W-OUT::J-OUT", trade_sim=1.0, cert_cov=1.0, offered_wage=34000.0)
        ranked = self.service.rank_candidates([ood, in_dist])
        self.assertEqual(ranked[0].pair_id, "W-IN::J-IN")
        self.assertEqual(ranked[1].pair_id, "W-OUT::J-OUT")
        self.assertTrue(ranked[1].ood_rejected)

    def test_multi_anomaly_triggers_ood_gate(self) -> None:
        anomalous = make_vector("W-ANOM::J-ANOM", anomaly_count=3)
        pred = self.service.score_single(anomalous)
        self.assertTrue(pred.ood_rejected)
        self.assertTrue(any(r.startswith("OOD_MULTI_ANOMALY") for r in pred.ood_reasons))

    def test_empty_ece_evaluation_returns_zero(self) -> None:
        metrics = self.service.evaluate_calibration_ece([], [])
        self.assertEqual(metrics.sample_count, 0)
        self.assertEqual(metrics.raw_ece, 0.0)
        self.assertEqual(metrics.calibrated_ece, 0.0)


if __name__ == "__main__":
    unittest.main()
