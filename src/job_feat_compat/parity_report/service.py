"""Service facade for dual-version parity audit receipts and safe cohort metric persistence."""

from __future__ import annotations

from typing import Any

from job_feat_compat.core.compat_ledger import CompatLedger
from job_feat_compat.degrade_switch.contracts import RoutedRecommendationSheet
from job_feat_compat.match_predictor.contracts import MatchPrediction
from job_feat_compat.missing_imputer.contracts import ImputedFeatureVector
from job_feat_compat.parity_report.contracts import ParityAuditReceipt, SafeCohortMetrics
from job_feat_compat.parity_report.snapshot_auditor import ParitySnapshotAuditor


class ParityReportService:
    """Audits v1/v2 feature alignment snapshots and persists audit receipts in SQLite WAL."""

    def __init__(self, ledger: CompatLedger, policy: dict[str, Any] | None = None) -> None:
        self._ledger = ledger
        self._auditor = ParitySnapshotAuditor(policy=policy)

    def compute_safe_metrics(
        self,
        ranked_pair_ids: list[str],
        labels_by_pair: dict[str, int],
        *,
        top_k: int = 5,
    ) -> SafeCohortMetrics:
        return self._auditor.evaluate_safe_metrics(
            ranked_pair_ids,
            labels_by_pair,
            top_k=top_k,
        )

    def build_and_persist_receipt(
        self,
        *,
        v1_vectors: list[ImputedFeatureVector],
        v2_vectors: list[ImputedFeatureVector],
        v1_predictions: list[MatchPrediction],
        v2_predictions: list[MatchPrediction],
        routed_sheet: RoutedRecommendationSheet,
        labels_by_pair: dict[str, int] | None = None,
        receipt_id: str | None = None,
        top_k: int = 5,
    ) -> ParityAuditReceipt:
        receipt = self._auditor.build_receipt(
            receipt_id=receipt_id,
            v1_vectors=v1_vectors,
            v2_vectors=v2_vectors,
            v1_predictions=v1_predictions,
            v2_predictions=v2_predictions,
            routed_sheet=routed_sheet,
            labels_by_pair=labels_by_pair,
            top_k=top_k,
        )
        saved = self._ledger.save_parity_receipt(
            receipt_id=receipt.receipt_id,
            bridge_version=receipt.bridge_version,
            config_digest=receipt.config_digest,
            degrade_mode=receipt.degrade_mode,
            pair_count=receipt.pair_count,
            max_score_drift=receipt.max_score_drift,
            empty_positive_state=receipt.safe_metrics.empty_state_code,
            payload=receipt.to_dict(),
        )
        return ParityAuditReceipt(
            receipt_id=receipt.receipt_id,
            bridge_version=receipt.bridge_version,
            config_digest=receipt.config_digest,
            degrade_mode=receipt.degrade_mode,
            pair_count=receipt.pair_count,
            max_score_drift=receipt.max_score_drift,
            mean_score_drift=receipt.mean_score_drift,
            rank_inversions=receipt.rank_inversions,
            parity_status=receipt.parity_status,
            safe_metrics=receipt.safe_metrics,
            pair_diffs=receipt.pair_diffs,
            fallback_recommendation_count=receipt.fallback_recommendation_count,
            created_at=saved.get("created_at", ""),
        )

    def get_receipt(self, receipt_id: str) -> dict[str, Any] | None:
        return self._ledger.get_parity_receipt(receipt_id)

    def list_receipts(self, limit: int = 20) -> list[dict[str, Any]]:
        return self._ledger.list_parity_receipts(limit=limit)
