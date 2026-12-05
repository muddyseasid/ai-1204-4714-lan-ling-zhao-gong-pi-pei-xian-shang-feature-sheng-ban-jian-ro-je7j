"""Public contracts for blue-collar worker and job realtime feature frames."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


CANONICAL_TRADES: tuple[str, ...] = (
    "electrician",
    "welder",
    "forklift",
    "assembly",
    "warehouse",
    "courier",
    "general_labor",
)

CANONICAL_CERTS: tuple[str, ...] = (
    "low_voltage_electrician",
    "high_voltage_electrician",
    "welding_permit",
    "forklift_n1",
    "health_card",
    "driver_c1",
)


@dataclass(frozen=True)
class AnomalyFlag:
    field_name: str
    code: str
    raw_value: Any
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WorkerRawFrame:
    worker_id: str
    schema_version: str
    request_time: str
    payload: dict[str, Any]


@dataclass(frozen=True)
class JobRawFrame:
    job_id: str
    schema_version: str
    payload: dict[str, Any]


@dataclass(frozen=True)
class NormalizedWorkerProfile:
    worker_id: str
    schema_version: str
    request_time: str
    trade: str
    city: str
    certifications: tuple[str, ...]
    expected_monthly_wage: float | None
    years_experience: float | None
    reliability_score: float | None
    shift_preference: str
    max_commute_km: float | None
    is_cold_start: bool
    trade_vector: tuple[float, ...]
    cert_vector: tuple[float, ...]
    missing_fields: tuple[str, ...] = field(default_factory=tuple)
    anomalies: tuple[AnomalyFlag, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["certifications"] = list(self.certifications)
        data["trade_vector"] = list(self.trade_vector)
        data["cert_vector"] = list(self.cert_vector)
        data["missing_fields"] = list(self.missing_fields)
        data["anomalies"] = [flag.to_dict() for flag in self.anomalies]
        return data


@dataclass(frozen=True)
class NormalizedJobProfile:
    job_id: str
    schema_version: str
    title: str
    trade: str
    city: str
    required_certs: tuple[str, ...]
    offered_monthly_wage: float | None
    min_years_experience: float | None
    shift_type: str
    commute_distance_km: float | None
    urgency_level: int
    is_cold_start_job: bool
    trade_vector: tuple[float, ...]
    cert_vector: tuple[float, ...]
    missing_fields: tuple[str, ...] = field(default_factory=tuple)
    anomalies: tuple[AnomalyFlag, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["required_certs"] = list(self.required_certs)
        data["trade_vector"] = list(self.trade_vector)
        data["cert_vector"] = list(self.cert_vector)
        data["missing_fields"] = list(self.missing_fields)
        data["anomalies"] = [flag.to_dict() for flag in self.anomalies]
        return data


@dataclass(frozen=True)
class PairFeatureFrame:
    pair_id: str
    worker: NormalizedWorkerProfile
    job: NormalizedJobProfile
    trade_similarity: float
    cert_coverage: float
    shift_match: float
    city_match: float
    wage_gap_ratio: float | None
    missing_ratio: float
    anomaly_count: int
    raw_numeric_features: dict[str, float | None]

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "worker": self.worker.to_dict(),
            "job": self.job.to_dict(),
            "trade_similarity": self.trade_similarity,
            "cert_coverage": self.cert_coverage,
            "shift_match": self.shift_match,
            "city_match": self.city_match,
            "wage_gap_ratio": self.wage_gap_ratio,
            "missing_ratio": self.missing_ratio,
            "anomaly_count": self.anomaly_count,
            "raw_numeric_features": dict(self.raw_numeric_features),
        }
