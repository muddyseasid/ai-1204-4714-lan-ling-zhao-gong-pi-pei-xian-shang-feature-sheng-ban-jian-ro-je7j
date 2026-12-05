"""Public contracts for dual-version feature alignment verification and safe cohort audit receipts."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


STATE_OK = "OK"
STATE_EMPTY_COHORT = "EMPTY_COHORT"
STATE_EMPTY_POSITIVE = "EMPTY_POSITIVE_COHORT"


@dataclass(frozen=True)
class PairAlignmentDiff:
    pair_id: str
    v1_score: float
    v2_score: float
    abs_score_drift: float
    max_feature_delta: float
    v1_rank: int
    v2_rank: int
    rank_shift: int
    aligned: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SafeCohortMetrics:
    total_count: int
    positive_count: int
    top_k: int
    empty_state_code: str
    positive_rate: float | None
    precision_at_k: float | None
    recall_at_k: float | None
    f1_at_k: float | None
    mrr: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ParityAuditReceipt:
    receipt_id: str
    bridge_version: str
    config_digest: str
    degrade_mode: str
    pair_count: int
    max_score_drift: float
    mean_score_drift: float
    rank_inversions: int
    parity_status: str
    safe_metrics: SafeCohortMetrics
    pair_diffs: tuple[PairAlignmentDiff, ...] = field(default_factory=tuple)
    fallback_recommendation_count: int = 0
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "receipt_id": self.receipt_id,
            "bridge_version": self.bridge_version,
            "config_digest": self.config_digest,
            "degrade_mode": self.degrade_mode,
            "pair_count": self.pair_count,
            "max_score_drift": self.max_score_drift,
            "mean_score_drift": self.mean_score_drift,
            "rank_inversions": self.rank_inversions,
            "parity_status": self.parity_status,
            "safe_metrics": self.safe_metrics.to_dict(),
            "pair_diffs": [item.to_dict() for item in self.pair_diffs],
            "fallback_recommendation_count": self.fallback_recommendation_count,
            "created_at": self.created_at,
        }
