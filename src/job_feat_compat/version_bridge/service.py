"""Service facade for schema bridge persistence, overlap detection (TRAP-25), and locking (TRAP-26)."""

from __future__ import annotations

from typing import Any

from job_feat_compat.core.compat_ledger import CompatLedger
from job_feat_compat.version_bridge.contracts import (
    BridgedPayloadResult,
    BridgeRegistrationOutcome,
    SchemaBridgeSpec,
    WindowOverlapConflict,
)
from job_feat_compat.version_bridge.schema_registry import (
    DEFAULT_TRANSFORM_RULES,
    DEFAULT_V1_TO_V2_MAPPING,
    SchemaBridgeEngine,
)


class VersionBridgeService:
    """Manages versioned feature schema bridges persisted in SQLite WAL."""

    def __init__(self, ledger: CompatLedger) -> None:
        self._ledger = ledger
        self._engine = SchemaBridgeEngine()

    @staticmethod
    def _row_to_spec(row: dict[str, Any]) -> SchemaBridgeSpec:
        return SchemaBridgeSpec(
            bridge_id=row["bridge_id"],
            source_version=row["source_version"],
            target_version=row["target_version"],
            effective_start=row["effective_start"],
            effective_end=row["effective_end"],
            field_mapping=dict(row["field_mapping"]),
            transform_rules=dict(row["transform_rules"]),
            config_digest=row["config_digest"],
            status=row["status"],
            conflict_note=row["conflict_note"],
            lock_version=int(row["lock_version"]),
            updated_at=row["updated_at"],
        )

    def list_bridges(self) -> list[SchemaBridgeSpec]:
        return [self._row_to_spec(row) for row in self._ledger.list_schema_bridges()]

    def get_bridge(self, bridge_id: str) -> SchemaBridgeSpec | None:
        row = self._ledger.get_schema_bridge(bridge_id)
        return self._row_to_spec(row) if row is not None else None

    def seed_default_v1_v2_bridge(
        self,
        *,
        bridge_id: str = "bridge-v1-v2-primary",
        effective_start: str = "2026-01-01T00:00:00Z",
        effective_end: str = "2027-01-01T00:00:00Z",
    ) -> SchemaBridgeSpec:
        existing = self.get_bridge(bridge_id)
        if existing is not None:
            return existing
        outcome = self.register_or_upgrade_bridge(
            bridge_id=bridge_id,
            source_version="v1.0",
            target_version="v2.0",
            effective_start=effective_start,
            effective_end=effective_end,
            field_mapping=dict(DEFAULT_V1_TO_V2_MAPPING),
            transform_rules=dict(DEFAULT_TRANSFORM_RULES),
            expected_lock_version=0,
        )
        return outcome.bridge

    def detect_window_overlaps(
        self,
        *,
        bridge_id: str,
        source_version: str,
        target_version: str,
        effective_start: str,
        effective_end: str,
    ) -> list[WindowOverlapConflict]:
        existing = self.list_bridges()
        return self._engine.find_overlaps(
            candidate_id=bridge_id,
            source_version=source_version,
            target_version=target_version,
            effective_start=effective_start,
            effective_end=effective_end,
            existing_bridges=existing,
        )

    def register_or_upgrade_bridge(
        self,
        *,
        bridge_id: str,
        source_version: str,
        target_version: str,
        effective_start: str,
        effective_end: str,
        field_mapping: dict[str, str],
        transform_rules: dict[str, Any] | None = None,
        expected_lock_version: int | None = None,
        desired_status: str = "ACTIVE",
    ) -> BridgeRegistrationOutcome:
        self._engine.validate_window(effective_start, effective_end)
        conflicts: list[WindowOverlapConflict] = []
        status = desired_status
        conflict_note = ""

        if desired_status == "ACTIVE":
            conflicts = self.detect_window_overlaps(
                bridge_id=bridge_id,
                source_version=source_version,
                target_version=target_version,
                effective_start=effective_start,
                effective_end=effective_end,
            )
            if conflicts:
                status = "CONFLICT"
                conflict_note = "; ".join(item.detail for item in conflicts)

        saved = self._ledger.upsert_schema_bridge(
            bridge_id=bridge_id,
            source_version=source_version,
            target_version=target_version,
            effective_start=effective_start,
            effective_end=effective_end,
            field_mapping=field_mapping,
            transform_rules=transform_rules or {},
            status=status,
            conflict_note=conflict_note,
            expected_lock_version=expected_lock_version,
        )
        spec = self._row_to_spec(saved)
        purged = 0
        if spec.status == "ACTIVE":
            purged = self._ledger.purge_stale_cache(spec.target_version, spec.config_digest)
        return BridgeRegistrationOutcome(
            bridge=spec,
            has_conflict=bool(conflicts),
            conflicts=tuple(conflicts),
            purged_cache_entries=purged,
        )

    def resolve_active_bridge(
        self,
        *,
        source_version: str = "v1.0",
        target_version: str = "v2.0",
        at_time: str = "2026-10-15T10:00:00Z",
    ) -> SchemaBridgeSpec:
        candidates = [
            spec
            for spec in self.list_bridges()
            if spec.source_version == source_version
            and spec.target_version == target_version
            and self._engine.is_effective_at(spec, at_time)
        ]
        if not candidates:
            raise LookupError(
                f"No active schema bridge for {source_version}->{target_version} at {at_time}"
            )
        candidates.sort(key=lambda s: (s.lock_version, s.updated_at), reverse=True)
        return candidates[0]

    def active_version_stamp(
        self,
        *,
        source_version: str = "v1.0",
        target_version: str = "v2.0",
        at_time: str = "2026-10-15T10:00:00Z",
    ) -> tuple[str, str]:
        spec = self.resolve_active_bridge(
            source_version=source_version,
            target_version=target_version,
            at_time=at_time,
        )
        return f"{spec.bridge_id}:{spec.target_version}:v{spec.lock_version}", spec.config_digest

    def bridge_v1_to_v2(
        self,
        v1_payload: dict[str, Any],
        *,
        at_time: str = "2026-10-15T10:00:00Z",
        source_version: str = "v1.0",
        target_version: str = "v2.0",
    ) -> BridgedPayloadResult:
        spec = self.resolve_active_bridge(
            source_version=source_version,
            target_version=target_version,
            at_time=at_time,
        )
        return self._engine.apply_forward(spec, v1_payload)

    def bridge_v2_to_v1(
        self,
        v2_payload: dict[str, Any],
        *,
        at_time: str = "2026-10-15T10:00:00Z",
        source_version: str = "v1.0",
        target_version: str = "v2.0",
    ) -> BridgedPayloadResult:
        spec = self.resolve_active_bridge(
            source_version=source_version,
            target_version=target_version,
            at_time=at_time,
        )
        return self._engine.apply_backward(spec, v2_payload)
