"""Public contracts for calibrated worker-job match scoring, OOD gating, and batch invariance."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class CalibrationConfig:
    temperature: float = 1.65
    ood_zscore_threshold: float = 4.2
    ood_distance_threshold_km: float = 90.0
    ood_low_monthly_wage: float = 2200.0
    ood_high_monthly_wage: float = 28000.0
    min_confidence_for_model: float = 0.22
    ece_bins: int = 5

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MatchPrediction:
    pair_id: str
    worker_id: str
    job_id: str
    trade: str
    city: str
    bridge_version: str
    config_digest: str
    raw_logit: float
    raw_probability: float
    calibrated_probability: float
    temperature: float
    ood_rejected: bool
    ood_reasons: tuple[str, ...] = field(default_factory=tuple)
    missing_ratio: float = 0.0
    feature_contributions: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "worker_id": self.worker_id,
            "job_id": self.job_id,
            "trade": self.trade,
            "city": self.city,
            "bridge_version": self.bridge_version,
            "config_digest": self.config_digest,
            "raw_logit": self.raw_logit,
            "raw_probability": self.raw_probability,
            "calibrated_probability": self.calibrated_probability,
            "temperature": self.temperature,
            "ood_rejected": self.ood_rejected,
            "ood_reasons": list(self.ood_reasons),
            "missing_ratio": self.missing_ratio,
            "feature_contributions": dict(self.feature_contributions),
        }


@dataclass(frozen=True)
class CalibrationMetrics:
    sample_count: int
    raw_ece: float
    calibrated_ece: float
    ece_reduction: float
    temperature: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BatchInvarianceCheck:
    sample_count: int
    invariant: bool
    max_abs_diff: float
    order_consistent: bool
    mismatched_pairs: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_count": self.sample_count,
            "invariant": self.invariant,
            "max_abs_diff": self.max_abs_diff,
            "order_consistent": self.order_consistent,
            "mismatched_pairs": list(self.mismatched_pairs),
        }
