"""Public contracts for automatic degrade switching and cold-start fallback recommendation routing."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


MODE_FULL_MODEL = "FULL_MODEL"
MODE_SKILL_RULE = "SKILL_RULE_FALLBACK"
MODE_REGIONAL_FLOOR = "REGIONAL_URGENT_FLOOR"

VALID_DEGRADE_MODES: tuple[str, ...] = (
    MODE_FULL_MODEL,
    MODE_SKILL_RULE,
    MODE_REGIONAL_FLOOR,
)


@dataclass(frozen=True)
class DegradeSwitchState:
    scope_key: str
    active_mode: str
    reason: str
    missing_ratio: float
    source_available: bool
    manual_override: bool
    lock_version: int
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FallbackRecommendationItem:
    rank: int
    worker_id: str
    job_id: str
    title: str
    trade: str
    city: str
    final_score: float
    route_source: str
    ood_rejected: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RoutedRecommendationSheet:
    scope_key: str
    active_mode: str
    switch_lock_version: int
    reason: str
    bridge_version: str
    config_digest: str
    avg_missing_ratio: float
    ood_count: int
    recommendations: tuple[FallbackRecommendationItem, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope_key": self.scope_key,
            "active_mode": self.active_mode,
            "switch_lock_version": self.switch_lock_version,
            "reason": self.reason,
            "bridge_version": self.bridge_version,
            "config_digest": self.config_digest,
            "avg_missing_ratio": self.avg_missing_ratio,
            "ood_count": self.ood_count,
            "recommendations": [item.to_dict() for item in self.recommendations],
        }
