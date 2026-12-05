"""Dual-version alignment snapshot auditor and zero-positive safe metric evaluator (TRAP-43)."""

from __future__ import annotations

import hashlib
from typing import Any

from job_feat_compat.degrade_switch.contracts import RoutedRecommendationSheet
from job_feat_compat.match_predictor.contracts import MatchPrediction
from job_feat_compat.missing_imputer.contracts import ImputedFeatureVector
from job_feat_compat.parity_report.contracts import (
    STATE_EMPTY_COHORT,
    STATE_EMPTY_POSITIVE,
    STATE_OK,
    PairAlignmentDiff,
    ParityAuditReceipt,
    SafeCohortMetrics,
)


class ParitySnapshotAuditor:
    """Computes v1-vs-v2 alignment drift, rank inversions, and division-by-zero safe cohort metrics."""

    def __init__(self, policy: dict[str, Any] | None = None) -> None:
        thresholds = (policy or {}).get("degrade_thresholds", {})
        self.drift_alert_threshold = float(thresholds.get("parity_drift_alert", 0.12))

    @staticmethod
    def _rank_map(predictions: list[MatchPrediction]) -> dict[str, int]:
        ordered = sorted(
            predictions,
            key=lambda p: (p.ood_rejected, -round(p.calibrated_probability, 12), p.pair_id),
        )
        return {pred.pair_id: idx + 1 for idx, pred in enumerate(ordered)}

    def compute_alignment_diffs(
        self,
        *,
        v1_vectors: list[ImputedFeatureVector],
        v2_vectors: list[ImputedFeatureVector],
        v1_predictions: list[MatchPrediction],
        v2_predictions: list[MatchPrediction],
    ) -> tuple[tuple[PairAlignmentDiff, ...], float, float, int]:
        v1_vec_map = {v.pair_id: v for v in v1_vectors}
        v2_vec_map = {v.pair_id: v for v in v2_vectors}
        v1_pred_map = {p.pair_id: p for p in v1_predictions}
        v2_pred_map = {p.pair_id: p for p in v2_predictions}
        v1_ranks = self._rank_map(v1_predictions)
        v2_ranks = self._rank_map(v2_predictions)

        shared_ids = sorted(set(v1_pred_map) & set(v2_pred_map))
        diffs: list[PairAlignmentDiff] = []
        for pid in shared_ids:
            p1 = v1_pred_map[pid]
            p2 = v2_pred_map[pid]
            score_drift = round(abs(p1.calibrated_probability - p2.calibrated_probability), 6)

            max_feat_delta = 0.0
            vec1 = v1_vec_map.get(pid)
            vec2 = v2_vec_map.get(pid)
            if vec1 is not None and vec2 is not None:
                all_keys = set(vec1.standardized_values) | set(vec2.standardized_values)
                for key in all_keys:
                    d = abs(
                        vec1.standardized_values.get(key, 0.0)
                        - vec2.standardized_values.get(key, 0.0)
                    )
                    max_feat_delta = max(max_feat_delta, d)

            r1 = v1_ranks.get(pid, 0)
            r2 = v2_ranks.get(pid, 0)
            diffs.append(
                PairAlignmentDiff(
                    pair_id=pid,
                    v1_score=p1.calibrated_probability,
                    v2_score=p2.calibrated_probability,
                    abs_score_drift=score_drift,
                    max_feature_delta=round(max_feat_delta, 6),
                    v1_rank=r1,
                    v2_rank=r2,
                    rank_shift=abs(r1 - r2),
                    aligned=(score_drift <= self.drift_alert_threshold),
                )
            )

        inversions = 0
        for i in range(len(shared_ids)):
            for j in range(i + 1, len(shared_ids)):
                a, b = shared_ids[i], shared_ids[j]
                if (v1_ranks[a] - v1_ranks[b]) * (v2_ranks[a] - v2_ranks[b]) < 0:
                    inversions += 1

        max_drift = max((d.abs_score_drift for d in diffs), default=0.0)
        mean_drift = round(sum(d.abs_score_drift for d in diffs) / len(diffs), 6) if diffs else 0.0
        return tuple(diffs), round(max_drift, 6), mean_drift, inversions

    @staticmethod
    def evaluate_safe_metrics(
        ranked_pair_ids: list[str],
        labels_by_pair: dict[str, int],
        *,
        top_k: int = 5,
    ) -> SafeCohortMetrics:
        total = len(ranked_pair_ids)
        if total == 0:
            return SafeCohortMetrics(
                total_count=0,
                positive_count=0,
                top_k=top_k,
                empty_state_code=STATE_EMPTY_COHORT,
                positive_rate=None,
                precision_at_k=None,
                recall_at_k=None,
                f1_at_k=None,
                mrr=None,
            )

        positives = sum(1 for pid in ranked_pair_ids if int(labels_by_pair.get(pid, 0)) > 0)
        if positives == 0:
            return SafeCohortMetrics(
                total_count=total,
                positive_count=0,
                top_k=min(top_k, total),
                empty_state_code=STATE_EMPTY_POSITIVE,
                positive_rate=0.0,
                precision_at_k=0.0,
                recall_at_k=None,
                f1_at_k=None,
                mrr=None,
            )

        effective_k = max(1, min(top_k, total))
        top_slice = ranked_pair_ids[:effective_k]
        hits_at_k = sum(1 for pid in top_slice if int(labels_by_pair.get(pid, 0)) > 0)
        precision_k = hits_at_k / effective_k
        recall_k = hits_at_k / positives
        f1_k = (
            (2.0 * precision_k * recall_k) / (precision_k + recall_k)
            if (precision_k + recall_k) > 0.0
            else 0.0
        )

        mrr_val = 0.0
        for idx, pid in enumerate(ranked_pair_ids, start=1):
            if int(labels_by_pair.get(pid, 0)) > 0:
                mrr_val = 1.0 / idx
                break

        return SafeCohortMetrics(
            total_count=total,
            positive_count=positives,
            top_k=effective_k,
            empty_state_code=STATE_OK,
            positive_rate=round(positives / total, 6),
            precision_at_k=round(precision_k, 6),
            recall_at_k=round(recall_k, 6),
            f1_at_k=round(f1_k, 6),
            mrr=round(mrr_val, 6),
        )

    def build_receipt(
        self,
        *,
        receipt_id: str | None,
        v1_vectors: list[ImputedFeatureVector],
        v2_vectors: list[ImputedFeatureVector],
        v1_predictions: list[MatchPrediction],
        v2_predictions: list[MatchPrediction],
        routed_sheet: RoutedRecommendationSheet,
        labels_by_pair: dict[str, int] | None = None,
        top_k: int = 5,
    ) -> ParityAuditReceipt:
        diffs, max_drift, mean_drift, inversions = self.compute_alignment_diffs(
            v1_vectors=v1_vectors,
            v2_vectors=v2_vectors,
            v1_predictions=v1_predictions,
            v2_predictions=v2_predictions,
        )
        ordered_ids = [
            f"{item.worker_id}::{item.job_id}" for item in routed_sheet.recommendations
        ]
        safe_metrics = self.evaluate_safe_metrics(
            ordered_ids,
            labels_by_pair or {},
            top_k=top_k,
        )
        status = "PASS" if max_drift <= self.drift_alert_threshold else "DRIFT_ALERT"
        if routed_sheet.active_mode != "FULL_MODEL":
            status = f"{status}_DEGRADED"

        rid = receipt_id
        if not rid:
            seed = f"{routed_sheet.bridge_version}:{routed_sheet.config_digest}:{len(diffs)}:{max_drift}"
            rid = "RCPT-" + hashlib.sha256(seed.encode("utf-8")).hexdigest()[:10].upper()

        return ParityAuditReceipt(
            receipt_id=rid,
            bridge_version=routed_sheet.bridge_version,
            config_digest=routed_sheet.config_digest,
            degrade_mode=routed_sheet.active_mode,
            pair_count=len(diffs),
            max_score_drift=max_drift,
            mean_score_drift=mean_drift,
            rank_inversions=inversions,
            parity_status=status,
            safe_metrics=safe_metrics,
            pair_diffs=diffs,
            fallback_recommendation_count=len(routed_sheet.recommendations),
        )
