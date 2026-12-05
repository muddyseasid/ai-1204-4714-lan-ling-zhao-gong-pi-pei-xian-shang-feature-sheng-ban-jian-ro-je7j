"""Two-way match scorer with temperature scaling, OOD rejection (TRAP-44), and batch invariance (TRAP-53)."""

from __future__ import annotations

import math
from typing import Any

from job_feat_compat.match_predictor.contracts import (
    CalibrationConfig,
    CalibrationMetrics,
    MatchPrediction,
)
from job_feat_compat.missing_imputer.contracts import ImputedFeatureVector


def stable_sigmoid(logit: float) -> float:
    if logit >= 0.0:
        z = math.exp(-min(logit, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(logit, -60.0))
    return z / (1.0 + z)


class CalibratedMatchScorer:
    """Stateless per-item scorer guaranteeing exact single-vs-batch invariance and OOD gating."""

    def __init__(self, config: CalibrationConfig | None = None) -> None:
        self.config = config or CalibrationConfig()
        if self.config.temperature <= 0.0:
            raise ValueError("Calibration temperature must be strictly positive")

    def detect_ood(self, vector: ImputedFeatureVector) -> tuple[bool, tuple[str, ...]]:
        reasons: list[str] = []
        imp = vector.imputed_values
        std = vector.standardized_values

        offered_wage = imp.get("offered_monthly_wage", 0.0)
        expected_wage = imp.get("expected_monthly_wage", 0.0)
        if offered_wage > self.config.ood_high_monthly_wage or offered_wage < self.config.ood_low_monthly_wage:
            reasons.append(f"OOD_OFFERED_WAGE:{offered_wage}")
        if expected_wage > self.config.ood_high_monthly_wage or expected_wage < self.config.ood_low_monthly_wage:
            reasons.append(f"OOD_EXPECTED_WAGE:{expected_wage}")

        commute_km = imp.get("commute_distance_km", 0.0)
        if commute_km > self.config.ood_distance_threshold_km:
            reasons.append(f"OOD_COMMUTE_KM:{commute_km}")

        for fname, z_val in sorted(std.items()):
            if abs(z_val) >= self.config.ood_zscore_threshold:
                reasons.append(f"OOD_ZSCORE:{fname}={round(z_val, 3)}")

        if vector.anomaly_count >= 2:
            reasons.append(f"OOD_MULTI_ANOMALY:{vector.anomaly_count}")

        return bool(reasons), tuple(reasons)

    def score_vector(self, vector: ImputedFeatureVector) -> MatchPrediction:
        imp = vector.imputed_values
        exp_surplus = imp.get("years_experience", 0.0) - imp.get("min_years_experience", 0.0)
        exp_term = max(-1.5, min(1.5, exp_surplus * 0.35))
        wage_gap = max(-0.8, min(0.8, imp.get("wage_gap_ratio", 0.0)))
        commute_km = max(0.0, imp.get("commute_distance_km", 12.0))
        commute_penalty = -min(2.2, commute_km / 28.0)

        contributions: dict[str, float] = {
            "bias": -2.45,
            "trade_similarity": round(2.35 * vector.trade_similarity, 6),
            "cert_coverage": round(1.85 * vector.cert_coverage, 6),
            "shift_match": round(0.75 * vector.shift_match, 6),
            "city_match": round(0.90 * vector.city_match, 6),
            "wage_gap": round(1.40 * wage_gap, 6),
            "reliability": round(1.15 * (imp.get("reliability_score", 0.75) - 0.5), 6),
            "pit_hire_rate": round(1.10 * (imp.get("pit_hire_rate", 0.30) - 0.25), 6),
            "experience_fit": round(exp_term, 6),
            "commute_penalty": round(commute_penalty, 6),
            "missing_penalty": round(-1.10 * vector.missing_ratio, 6),
        }
        raw_logit = round(sum(contributions.values()), 6)
        raw_prob = round(stable_sigmoid(raw_logit), 6)
        scaled_logit = raw_logit / self.config.temperature
        calibrated_prob = round(stable_sigmoid(scaled_logit), 6)

        ood_rejected, ood_reasons = self.detect_ood(vector)
        if ood_rejected:
            calibrated_prob = round(min(calibrated_prob, self.config.min_confidence_for_model * 0.65), 6)

        return MatchPrediction(
            pair_id=vector.pair_id,
            worker_id=vector.worker_id,
            job_id=vector.job_id,
            trade=vector.trade,
            city=vector.city,
            bridge_version=vector.bridge_version,
            config_digest=vector.config_digest,
            raw_logit=raw_logit,
            raw_probability=raw_prob,
            calibrated_probability=calibrated_prob,
            temperature=self.config.temperature,
            ood_rejected=ood_rejected,
            ood_reasons=ood_reasons,
            missing_ratio=vector.missing_ratio,
            feature_contributions=contributions,
        )

    @staticmethod
    def compute_ece(
        probabilities: list[float],
        labels: list[int],
        *,
        num_bins: int = 5,
    ) -> float:
        if not probabilities or len(probabilities) != len(labels):
            return 0.0
        n = len(probabilities)
        bins: list[list[tuple[float, int]]] = [[] for _ in range(max(1, num_bins))]
        for prob, label in zip(probabilities, labels):
            clipped = max(0.0, min(1.0, float(prob)))
            idx = min(len(bins) - 1, int(clipped * len(bins)))
            bins[idx].append((clipped, int(label)))
        ece = 0.0
        for bucket in bins:
            if not bucket:
                continue
            avg_conf = sum(p for p, _ in bucket) / len(bucket)
            avg_acc = sum(y for _, y in bucket) / len(bucket)
            ece += (len(bucket) / n) * abs(avg_conf - avg_acc)
        return round(ece, 6)

    def evaluate_temperature_calibration(
        self,
        logits: list[float],
        labels: list[int],
        *,
        temperature: float | None = None,
    ) -> CalibrationMetrics:
        temp = self.config.temperature if temperature is None else float(temperature)
        raw_probs = [stable_sigmoid(x) for x in logits]
        cal_probs = [stable_sigmoid(x / temp) for x in logits]
        raw_ece = self.compute_ece(raw_probs, labels, num_bins=self.config.ece_bins)
        cal_ece = self.compute_ece(cal_probs, labels, num_bins=self.config.ece_bins)
        return CalibrationMetrics(
            sample_count=len(logits),
            raw_ece=raw_ece,
            calibrated_ece=cal_ece,
            ece_reduction=round(raw_ece - cal_ece, 6),
            temperature=temp,
        )

    @staticmethod
    def deterministic_rank(predictions: list[MatchPrediction]) -> list[MatchPrediction]:
        return sorted(
            predictions,
            key=lambda item: (
                item.ood_rejected,
                -round(item.calibrated_probability, 12),
                item.pair_id,
            ),
        )
