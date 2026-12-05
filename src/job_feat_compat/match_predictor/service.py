"""Service facade for calibrated match prediction, OOD rejection, and batch invariance checks."""

from __future__ import annotations

from typing import Any

from job_feat_compat.match_predictor.calibrated_scorer import CalibratedMatchScorer
from job_feat_compat.match_predictor.contracts import (
    BatchInvarianceCheck,
    CalibrationConfig,
    CalibrationMetrics,
    MatchPrediction,
)
from job_feat_compat.missing_imputer.contracts import ImputedFeatureVector


class MatchPredictorService:
    """Scores single and batched worker-job pairs with temperature calibration and batch invariance."""

    def __init__(self, policy: dict[str, Any] | None = None) -> None:
        cfg = policy or {}
        cal_cfg = cfg.get("calibration", {})
        wage_cfg = cfg.get("wage_bounds_cny", {})
        self._config = CalibrationConfig(
            temperature=float(cal_cfg.get("temperature", 1.65)),
            ood_zscore_threshold=float(cal_cfg.get("ood_zscore_threshold", 4.2)),
            ood_distance_threshold_km=float(cal_cfg.get("ood_distance_threshold_km", 90.0)),
            ood_low_monthly_wage=float(wage_cfg.get("ood_low_monthly", 2200.0)),
            ood_high_monthly_wage=float(wage_cfg.get("ood_high_monthly", 28000.0)),
            min_confidence_for_model=float(cal_cfg.get("min_confidence_for_model", 0.22)),
            ece_bins=int(cal_cfg.get("ece_bins", 5)),
        )
        self._scorer = CalibratedMatchScorer(self._config)

    @property
    def calibration_config(self) -> CalibrationConfig:
        return self._config

    def score_single(self, vector: ImputedFeatureVector) -> MatchPrediction:
        return self._scorer.score_vector(vector)

    def score_batch(self, vectors: list[ImputedFeatureVector]) -> list[MatchPrediction]:
        return [self._scorer.score_vector(vec) for vec in vectors]

    def rank_candidates(self, vectors: list[ImputedFeatureVector]) -> list[MatchPrediction]:
        scored = self.score_batch(vectors)
        return self._scorer.deterministic_rank(scored)

    def evaluate_calibration_ece(
        self,
        logits: list[float],
        labels: list[int],
        *,
        temperature: float | None = None,
    ) -> CalibrationMetrics:
        return self._scorer.evaluate_temperature_calibration(
            logits,
            labels,
            temperature=temperature,
        )

    def verify_batch_invariance(
        self,
        vectors: list[ImputedFeatureVector],
        *,
        tolerance: float = 1e-12,
    ) -> BatchInvarianceCheck:
        single_results = [self.score_single(vec) for vec in vectors]
        batch_results = self.score_batch(vectors)
        reversed_batch = self.score_batch(list(reversed(vectors)))
        reversed_by_id = {item.pair_id: item for item in reversed_batch}

        max_diff = 0.0
        mismatched: list[str] = []
        for s_item, b_item in zip(single_results, batch_results):
            rev_item = reversed_by_id[s_item.pair_id]
            diff = max(
                abs(s_item.calibrated_probability - b_item.calibrated_probability),
                abs(s_item.calibrated_probability - rev_item.calibrated_probability),
                abs(s_item.raw_logit - b_item.raw_logit),
            )
            max_diff = max(max_diff, diff)
            if diff > tolerance or s_item.ood_rejected != b_item.ood_rejected:
                mismatched.append(s_item.pair_id)

        single_rank_ids = [item.pair_id for item in self._scorer.deterministic_rank(single_results)]
        batch_rank_ids = [item.pair_id for item in self._scorer.deterministic_rank(batch_results)]
        rev_rank_ids = [item.pair_id for item in self._scorer.deterministic_rank(reversed_batch)]
        order_consistent = single_rank_ids == batch_rank_ids == rev_rank_ids

        return BatchInvarianceCheck(
            sample_count=len(vectors),
            invariant=(len(mismatched) == 0 and order_consistent),
            max_abs_diff=max_diff,
            order_consistent=order_consistent,
            mismatched_pairs=tuple(mismatched),
        )
