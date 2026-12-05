"""Schema version bridge registry with effective-window overlap detection and field transforms."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from job_feat_compat.version_bridge.contracts import (
    BridgedPayloadResult,
    SchemaBridgeSpec,
    WindowOverlapConflict,
)

DEFAULT_V1_TO_V2_MAPPING: dict[str, str] = {
    "uid": "worker_id",
    "jid": "job_id",
    "job_type": "trade",
    "region_code": "city",
    "cert_tags": "certifications",
    "cert_requirements": "required_certs",
    "salary_expect_cny": "expected_monthly_wage",
    "job_salary_cny": "offered_monthly_wage",
    "work_years": "years_experience",
    "req_years": "min_years_experience",
    "attendance_rate": "reliability_score",
    "shift_pref": "shift_preference",
    "shift": "shift_type",
    "distance_km": "commute_distance_km",
    "commute_limit_km": "max_commute_km",
    "job_title": "title",
}

DEFAULT_TRANSFORM_RULES: dict[str, Any] = {
    "expected_monthly_wage": {"op": "scale", "factor": 1.0, "fallback_hourly_key": "hourly_wage", "hours_per_month": 208.0},
    "offered_monthly_wage": {"op": "scale", "factor": 1.0, "fallback_hourly_key": "hourly_pay", "hours_per_month": 208.0},
    "reliability_score": {"op": "percent_to_unit", "threshold": 1.0},
}


def parse_utc_iso(timestamp: str) -> datetime:
    cleaned = timestamp.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class SchemaBridgeEngine:
    """Validates schema effective windows (TRAP-25) and executes deterministic v1 <-> v2 bridging."""

    @staticmethod
    def validate_window(effective_start: str, effective_end: str) -> tuple[datetime, datetime]:
        start_dt = parse_utc_iso(effective_start)
        end_dt = parse_utc_iso(effective_end)
        if end_dt <= start_dt:
            raise ValueError(
                f"Invalid effective window: end ({effective_end}) must be after start ({effective_start})"
            )
        return start_dt, end_dt

    def find_overlaps(
        self,
        candidate_id: str,
        source_version: str,
        target_version: str,
        effective_start: str,
        effective_end: str,
        existing_bridges: list[SchemaBridgeSpec],
    ) -> list[WindowOverlapConflict]:
        cand_start, cand_end = self.validate_window(effective_start, effective_end)
        conflicts: list[WindowOverlapConflict] = []
        for other in existing_bridges:
            if other.bridge_id == candidate_id:
                continue
            if other.status == "RETIRED":
                continue
            if (other.source_version, other.target_version) != (source_version, target_version):
                continue
            other_start = parse_utc_iso(other.effective_start)
            other_end = parse_utc_iso(other.effective_end)
            overlap_start = max(cand_start, other_start)
            overlap_end = min(cand_end, other_end)
            if overlap_start < overlap_end:
                conflicts.append(
                    WindowOverlapConflict(
                        candidate_bridge_id=candidate_id,
                        existing_bridge_id=other.bridge_id,
                        version_pair=f"{source_version}->{target_version}",
                        overlap_start=overlap_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        overlap_end=overlap_end.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        detail=(
                            f"Window [{effective_start}, {effective_end}) overlaps with "
                            f"{other.bridge_id} [{other.effective_start}, {other.effective_end})"
                        ),
                    )
                )
        return conflicts

    def is_effective_at(self, spec: SchemaBridgeSpec, moment_iso: str) -> bool:
        if spec.status != "ACTIVE":
            return False
        moment = parse_utc_iso(moment_iso)
        start_dt = parse_utc_iso(spec.effective_start)
        end_dt = parse_utc_iso(spec.effective_end)
        return start_dt <= moment < end_dt

    def apply_forward(self, spec: SchemaBridgeSpec, v1_payload: dict[str, Any]) -> BridgedPayloadResult:
        mapped: dict[str, Any] = {}
        applied: list[str] = []
        unmapped: list[str] = []
        known_target_keys = set(spec.field_mapping.values())

        for key, value in v1_payload.items():
            if key in spec.field_mapping:
                target_key = spec.field_mapping[key]
                mapped[target_key] = value
                applied.append(f"rename:{key}->{target_key}")
            elif key in known_target_keys or key in {
                "schema_version",
                "request_time",
                "registered_days",
                "urgency_level",
                "is_cold_start",
                "is_cold_start_job",
            }:
                mapped[key] = value
            else:
                mapped[key] = value
                unmapped.append(key)

        for target_field, rule in spec.transform_rules.items():
            op = rule.get("op")
            if op == "scale":
                if target_field not in mapped or mapped[target_field] is None:
                    hourly_key = rule.get("fallback_hourly_key")
                    if hourly_key and v1_payload.get(hourly_key) is not None:
                        try:
                            hourly_val = float(v1_payload[hourly_key])
                            hours = float(rule.get("hours_per_month", 208.0))
                            mapped[target_field] = round(hourly_val * hours, 2)
                            applied.append(f"hourly_to_monthly:{hourly_key}->{target_field}")
                        except (TypeError, ValueError):
                            pass
                if mapped.get(target_field) is not None:
                    factor = float(rule.get("factor", 1.0))
                    if factor != 1.0:
                        try:
                            mapped[target_field] = round(float(mapped[target_field]) * factor, 4)
                            applied.append(f"scale:{target_field}*{factor}")
                        except (TypeError, ValueError):
                            pass
            elif op == "percent_to_unit" and mapped.get(target_field) is not None:
                try:
                    val = float(mapped[target_field])
                    threshold = float(rule.get("threshold", 1.0))
                    if val > threshold and val <= 100.0:
                        mapped[target_field] = round(val / 100.0, 4)
                        applied.append(f"percent_to_unit:{target_field}")
                except (TypeError, ValueError):
                    pass
            elif op == "default_if_missing":
                if mapped.get(target_field) is None:
                    mapped[target_field] = rule.get("value")
                    applied.append(f"default:{target_field}")

        mapped["schema_version"] = spec.target_version
        return BridgedPayloadResult(
            bridge_id=spec.bridge_id,
            source_version=spec.source_version,
            target_version=spec.target_version,
            config_digest=spec.config_digest,
            direction="v1_to_v2",
            mapped_payload=mapped,
            applied_transforms=tuple(applied),
            unmapped_fields=tuple(sorted(set(unmapped))),
        )

    def apply_backward(self, spec: SchemaBridgeSpec, v2_payload: dict[str, Any]) -> BridgedPayloadResult:
        reverse_map = {v: k for k, v in spec.field_mapping.items()}
        mapped: dict[str, Any] = {}
        applied: list[str] = []
        unmapped: list[str] = []

        for key, value in v2_payload.items():
            if key in reverse_map:
                src_key = reverse_map[key]
                mapped[src_key] = value
                applied.append(f"reverse_rename:{key}->{src_key}")
            elif key in {"schema_version", "request_time", "registered_days", "urgency_level"}:
                mapped[key] = value
            else:
                mapped[key] = value
                unmapped.append(key)

        for target_field, rule in spec.transform_rules.items():
            if rule.get("op") == "scale":
                factor = float(rule.get("factor", 1.0))
                src_key = reverse_map.get(target_field, target_field)
                if factor not in (0.0, 1.0) and mapped.get(src_key) is not None:
                    try:
                        mapped[src_key] = round(float(mapped[src_key]) / factor, 4)
                        applied.append(f"inverse_scale:{src_key}/{factor}")
                    except (TypeError, ValueError):
                        pass

        mapped["schema_version"] = spec.source_version
        return BridgedPayloadResult(
            bridge_id=spec.bridge_id,
            source_version=spec.source_version,
            target_version=spec.target_version,
            config_digest=spec.config_digest,
            direction="v2_to_v1",
            mapped_payload=mapped,
            applied_transforms=tuple(applied),
            unmapped_fields=tuple(sorted(set(unmapped))),
        )
