"""Public contracts for feature schema upgrade bridge registry and conflict detection."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class SchemaBridgeSpec:
    bridge_id: str
    source_version: str
    target_version: str
    effective_start: str
    effective_end: str
    field_mapping: dict[str, str]
    transform_rules: dict[str, Any] = field(default_factory=dict)
    config_digest: str = ""
    status: str = "ACTIVE"
    conflict_note: str = ""
    lock_version: int = 1
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WindowOverlapConflict:
    candidate_bridge_id: str
    existing_bridge_id: str
    version_pair: str
    overlap_start: str
    overlap_end: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BridgeRegistrationOutcome:
    bridge: SchemaBridgeSpec
    has_conflict: bool
    conflicts: tuple[WindowOverlapConflict, ...] = field(default_factory=tuple)
    purged_cache_entries: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "bridge": self.bridge.to_dict(),
            "has_conflict": self.has_conflict,
            "conflicts": [item.to_dict() for item in self.conflicts],
            "purged_cache_entries": self.purged_cache_entries,
        }


@dataclass(frozen=True)
class BridgedPayloadResult:
    bridge_id: str
    source_version: str
    target_version: str
    config_digest: str
    direction: str
    mapped_payload: dict[str, Any]
    applied_transforms: tuple[str, ...]
    unmapped_fields: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "bridge_id": self.bridge_id,
            "source_version": self.source_version,
            "target_version": self.target_version,
            "config_digest": self.config_digest,
            "direction": self.direction,
            "mapped_payload": dict(self.mapped_payload),
            "applied_transforms": list(self.applied_transforms),
            "unmapped_fields": list(self.unmapped_fields),
        }
