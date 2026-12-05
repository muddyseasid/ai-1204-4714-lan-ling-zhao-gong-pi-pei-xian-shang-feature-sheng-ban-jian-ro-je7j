"""Public contracts for Point-in-Time (PIT) historical feature extraction and leakage protection."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class HireEventRecord:
    event_id: str
    worker_id: str
    job_id: str
    trade: str
    city: str
    applied_at: str
    hired_at: str | None
    outcome: str
    offered_monthly_wage: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PitFeatureSnapshot:
    worker_id: str
    request_time: str
    pit_apply_count: int
    pit_hire_count: int
    pit_hire_rate: float | None
    recent_30d_apply_count: int
    avg_historical_wage: float | None
    blocked_future_events: int
    blocked_future_outcomes: int
    has_sufficient_history: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LeakageAuditResult:
    worker_id: str
    request_time: str
    invariant_preserved: bool
    baseline_snapshot: PitFeatureSnapshot
    mutated_snapshot: PitFeatureSnapshot
    diff_fields: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "worker_id": self.worker_id,
            "request_time": self.request_time,
            "invariant_preserved": self.invariant_preserved,
            "baseline_snapshot": self.baseline_snapshot.to_dict(),
            "mutated_snapshot": self.mutated_snapshot.to_dict(),
            "diff_fields": list(self.diff_fields),
        }
