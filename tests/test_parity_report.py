"""Unit tests for M7 parity_report: dual-version alignment audit and TRAP-43 empty-positive safe metrics."""

from __future__ import annotations

import unittest

from job_feat_compat.core.compat_ledger import CompatLedger, load_compat_policy
from job_feat_compat.degrade_switch.contracts import (
    MODE_FULL_MODEL,
    FallbackRecommendationItem,
    RoutedRecommendationSheet,
)
from job_feat_compat.match_predictor.contracts import MatchPrediction
from job_feat_compat.missing_imputer.contracts import ImputedFeatureVector
from job_feat_compat.parity_report import (
    STATE_EMPTY_COHORT,
    STATE_EMPTY_POSITIVE,
    STATE_OK,
    ParityReportService,
)


def make_pred(pair_id: str, prob: float) -> MatchPrediction:
    wid, jid = pair_id.split("::")
    return MatchPrediction(
        pair_id=pair_id,
        worker_id=wid,
        job_id=jid,
        trade="electrician",
        city="suzhou",
        bridge_version="bridge-v1-v2-primary:v2.0:v1",
        config_digest="digest001",
        raw_logit=1.0,
        raw_probability=prob,
        calibrated_probability=prob,
        temperature=1.65,
        ood_rejected=False,
    )


def make_vec(pair_id: str, z_wage: float) -> ImputedFeatureVector:
    wid, jid = pair_id.split("::")
    return ImputedFeatureVector(
        pair_id=pair_id,
        worker_id=wid,
        job_id=jid,
        trade="electrician",
        city="suzhou",
        bridge_version="bridge-v1-v2-primary:v2.0:v1",
        config_digest="digest001",
        imputed_values={"expected_monthly_wage": 8000.0},
        standardized_values={"expected_monthly_wage": z_wage},
        imputed_fields=(),
        imputation_sources={},
        zero_variance_guarded_fields=(),
        missing_ratio=0.0,
        trade_similarity=1.0,
        cert_coverage=1.0,
        shift_match=1.0,
        city_match=1.0,
        pit_apply_count=2,
        blocked_future_events=0,
        anomaly_count=0,
    )


def make_sheet(pair_ids: list[str], mode: str = MODE_FULL_MODEL) -> RoutedRecommendationSheet:
    items = []
    for idx, pid in enumerate(pair_ids, start=1):
        wid, jid = pid.split("::")
        items.append(
            FallbackRecommendationItem(
                rank=idx,
                worker_id=wid,
                job_id=jid,
                title=f"岗位-{jid}",
                trade="electrician",
                city="suzhou",
                final_score=round(0.9 - idx * 0.1, 4),
                route_source=mode,
                ood_rejected=False,
                reason="test",
            )
        )
    return RoutedRecommendationSheet(
        scope_key="global",
        active_mode=mode,
        switch_lock_version=1,
        reason="healthy",
        bridge_version="bridge-v1-v2-primary:v2.0:v1",
        config_digest="digest001",
        avg_missing_ratio=0.0,
        ood_count=0,
        recommendations=tuple(items),
    )


class TestParityReport(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = load_compat_policy()
        self.ledger = CompatLedger(":memory:")
        self.service = ParityReportService(self.ledger, policy=self.policy)

    def tearDown(self) -> None:
        self.ledger.close()

    def test_trap_43_empty_positive_cohort_safe_metrics(self) -> None:
        """TRAP-43: zero-positive evaluation cohort returns explicit EMPTY_POSITIVE_COHORT without 0/0 error."""
        metrics = self.service.compute_safe_metrics(
            ["W-1::J-1", "W-2::J-2", "W-3::J-3"],
            {"W-1::J-1": 0, "W-2::J-2": 0, "W-3::J-3": 0},
            top_k=3,
        )
        self.assertEqual(metrics.empty_state_code, STATE_EMPTY_POSITIVE)
        self.assertEqual(metrics.positive_count, 0)
        self.assertEqual(metrics.positive_rate, 0.0)
        self.assertEqual(metrics.precision_at_k, 0.0)
        self.assertIsNone(metrics.recall_at_k)
        self.assertIsNone(metrics.f1_at_k)
        self.assertIsNone(metrics.mrr)

    def test_empty_cohort_returns_explicit_empty_cohort_state(self) -> None:
        metrics = self.service.compute_safe_metrics([], {}, top_k=5)
        self.assertEqual(metrics.empty_state_code, STATE_EMPTY_COHORT)
        self.assertIsNone(metrics.precision_at_k)
        self.assertIsNone(metrics.recall_at_k)

    def test_non_empty_positive_cohort_computes_exact_precision_recall_mrr(self) -> None:
        metrics = self.service.compute_safe_metrics(
            ["W-1::J-1", "W-2::J-2", "W-3::J-3", "W-4::J-4"],
            {"W-1::J-1": 0, "W-2::J-2": 1, "W-3::J-3": 0, "W-4::J-4": 1},
            top_k=2,
        )
        self.assertEqual(metrics.empty_state_code, STATE_OK)
        self.assertAlmostEqual(metrics.precision_at_k or 0.0, 0.5)
        self.assertAlmostEqual(metrics.recall_at_k or 0.0, 0.5)
        self.assertAlmostEqual(metrics.f1_at_k or 0.0, 0.5)
        self.assertAlmostEqual(metrics.mrr or 0.0, 0.5)

    def test_aligned_v1_v2_snapshot_passes_and_persists_receipt(self) -> None:
        v1_vecs = [make_vec("W-1::J-1", 0.5), make_vec("W-2::J-2", -0.2)]
        v2_vecs = [make_vec("W-1::J-1", 0.5), make_vec("W-2::J-2", -0.2)]
        v1_preds = [make_pred("W-1::J-1", 0.81), make_pred("W-2::J-2", 0.42)]
        v2_preds = [make_pred("W-1::J-1", 0.80), make_pred("W-2::J-2", 0.43)]
        sheet = make_sheet(["W-1::J-1", "W-2::J-2"])

        receipt = self.service.build_and_persist_receipt(
            v1_vectors=v1_vecs,
            v2_vectors=v2_vecs,
            v1_predictions=v1_preds,
            v2_predictions=v2_preds,
            routed_sheet=sheet,
            labels_by_pair={"W-1::J-1": 1, "W-2::J-2": 0},
            receipt_id="RCPT-UNIT-001",
        )
        self.assertEqual(receipt.parity_status, "PASS")
        self.assertEqual(receipt.rank_inversions, 0)
        self.assertAlmostEqual(receipt.max_score_drift, 0.01)

        loaded = self.service.get_receipt("RCPT-UNIT-001")
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["pair_count"], 2)  # type: ignore[index]

    def test_large_drift_and_rank_inversion_triggers_drift_alert(self) -> None:
        v1_vecs = [make_vec("W-1::J-1", 0.5), make_vec("W-2::J-2", -0.2)]
        v2_vecs = [make_vec("W-1::J-1", -1.4), make_vec("W-2::J-2", 1.8)]
        v1_preds = [make_pred("W-1::J-1", 0.85), make_pred("W-2::J-2", 0.35)]
        v2_preds = [make_pred("W-1::J-1", 0.40), make_pred("W-2::J-2", 0.78)]
        sheet = make_sheet(["W-2::J-2", "W-1::J-1"])

        receipt = self.service.build_and_persist_receipt(
            v1_vectors=v1_vecs,
            v2_vectors=v2_vecs,
            v1_predictions=v1_preds,
            v2_predictions=v2_preds,
            routed_sheet=sheet,
            labels_by_pair={"W-1::J-1": 0, "W-2::J-2": 0},
            receipt_id="RCPT-DRIFT-002",
        )
        self.assertEqual(receipt.parity_status, "DRIFT_ALERT")
        self.assertEqual(receipt.rank_inversions, 1)
        self.assertGreater(receipt.max_score_drift, 0.40)
        self.assertEqual(receipt.safe_metrics.empty_state_code, STATE_EMPTY_POSITIVE)

    def test_list_receipts_returns_persisted_entries(self) -> None:
        v_vecs = [make_vec("W-1::J-1", 0.0)]
        v_preds = [make_pred("W-1::J-1", 0.7)]
        sheet = make_sheet(["W-1::J-1"])
        self.service.build_and_persist_receipt(
            v1_vectors=v_vecs,
            v2_vectors=v_vecs,
            v1_predictions=v_preds,
            v2_predictions=v_preds,
            routed_sheet=sheet,
            receipt_id="RCPT-LIST-A",
        )
        items = self.service.list_receipts(limit=5)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["receipt_id"], "RCPT-LIST-A")


if __name__ == "__main__":
    unittest.main()
