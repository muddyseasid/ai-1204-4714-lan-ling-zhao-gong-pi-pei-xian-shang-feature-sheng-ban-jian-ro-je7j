"""Public contracts for cold-start feature imputation, Welford standardization, and cache validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class WelfordStats:
    feature_name: str
    count: int
    mean: float
    variance: float
    std: float
    is_zero_variance: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CohortStatSummary:
    cohort_size: int
    feature_stats: dict[str, WelfordStats]
    group_medians: dict[str, dict[str, float]]
    imputer_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "cohort_size": self.cohort_size,
            "feature_stats": {k: v.to_dict() for k, v in self.feature_stats.items()},
            "group_medians": {k: dict(v) for k, v in self.group_medians.items()},
            "imputer_digest": self.imputer_digest,
        }


@dataclass(frozen=True)
class CacheResolutionTrace:
    cache_key: str
    cache_hit: bool
    stale_cache_rejected: bool
    cached_bridge_version: str | None
    cached_config_digest: str | None
    active_bridge_version: str
    active_config_digest: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ImputedFeatureVector:
    pair_id: str
    worker_id: str
    job_id: str
    trade: str
    city: str
    bridge_version: str
    config_digest: str
    imputed_values: dict[str, float]
    standardized_values: dict[str, float]
    imputed_fields: tuple[str, ...]
    imputation_sources: dict[str, str]
    zero_variance_guarded_fields: tuple[str, ...]
    missing_ratio: float
    trade_similarity: float
    cert_coverage: float
    shift_match: float
    city_match: float
    pit_apply_count: int
    blocked_future_events: int
    anomaly_count: int
    cache_trace: CacheResolutionTrace | None = field(default=None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "worker_id": self.worker_id,
            "job_id": self.job_id,
            "trade": self.trade,
            "city": self.city,
            "bridge_version": self.bridge_version,
            "config_digest": self.config_digest,
            "imputed_values": dict(self.imputed_values),
            "standardized_values": dict(self.standardized_values),
            "imputed_fields": list(self.imputed_fields),
            "imputation_sources": dict(self.imputation_sources),
            "zero_variance_guarded_fields": list(self.zero_variance_guarded_fields),
            "missing_ratio": self.missing_ratio,
            "trade_similarity": self.trade_similarity,
            "cert_coverage": self.cert_coverage,
            "shift_match": self.shift_match,
            "city_match": self.city_match,
            "pit_apply_count": self.pit_apply_count,
            "blocked_future_events": self.blocked_future_events,
            "anomaly_count": self.anomaly_count,
            "cache_trace": None if self.cache_trace is None else self.cache_trace.to_dict(),
        }

    @classmethod
    def from_cached_payload(
        cls,
        payload: dict[str, Any],
        cache_trace: CacheResolutionTrace,
    ) -> ImputedFeatureVector:
        return cls(
            pair_id=str(payload["pair_id"]),
            worker_id=str(payload["worker_id"]),
            job_id=str(payload["job_id"]),
            trade=str(payload["trade"]),
            city=str(payload["city"]),
            bridge_version=str(payload["bridge_version"]),
            config_digest=str(payload["config_digest"]),
            imputed_values={k: float(v) for k, v in payload["imputed_values"].items()},
            standardized_values={k: float(v) for k, v in payload["standardized_values"].items()},
            imputed_fields=tuple(payload["imputed_fields"]),
            imputation_sources={k: str(v) for k, v in payload["imputation_sources"].items()},
            zero_variance_guarded_fields=tuple(payload["zero_variance_guarded_fields"]),
            missing_ratio=float(payload["missing_ratio"]),
            trade_similarity=float(payload["trade_similarity"]),
            cert_coverage=float(payload["cert_coverage"]),
            shift_match=float(payload["shift_match"]),
            city_match=float(payload["city_match"]),
            pit_apply_count=int(payload["pit_apply_count"]),
            blocked_future_events=int(payload["blocked_future_events"]),
            anomaly_count=int(payload["anomaly_count"]),
            cache_trace=cache_trace,
        )
