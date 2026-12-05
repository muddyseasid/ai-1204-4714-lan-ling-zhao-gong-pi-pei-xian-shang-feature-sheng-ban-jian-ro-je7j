"""Point-in-Time (PIT) historical aggregation guard preventing future outcome leakage (TRAP-42)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from job_feat_compat.leakage_shield.contracts import (
    HireEventRecord,
    LeakageAuditResult,
    PitFeatureSnapshot,
)


def parse_event_timestamp(raw_ts: str) -> datetime:
    cleaned = raw_ts.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class PitLeakageGuard:
    """Computes strictly causal historical application/hire statistics as of request_time."""

    def __init__(self, lookback_days: int = 365, recent_window_days: int = 30) -> None:
        self.lookback_days = int(lookback_days)
        self.recent_window_days = int(recent_window_days)

    def aggregate_as_of(
        self,
        worker_id: str,
        request_time: str,
        events: list[HireEventRecord],
    ) -> PitFeatureSnapshot:
        req_dt = parse_event_timestamp(request_time)
        lookback_cutoff = req_dt - timedelta(days=self.lookback_days)
        recent_cutoff = req_dt - timedelta(days=self.recent_window_days)

        apply_count = 0
        hire_count = 0
        recent_apply = 0
        wage_sum = 0.0
        wage_count = 0
        blocked_future_events = 0
        blocked_future_outcomes = 0

        for ev in events:
            if ev.worker_id != worker_id:
                continue
            applied_dt = parse_event_timestamp(ev.applied_at)
            if applied_dt > req_dt:
                blocked_future_events += 1
                continue
            if applied_dt < lookback_cutoff:
                continue

            apply_count += 1
            if applied_dt >= recent_cutoff:
                recent_apply += 1
            if ev.offered_monthly_wage > 0.0:
                wage_sum += ev.offered_monthly_wage
                wage_count += 1

            if ev.outcome.upper() == "HIRED":
                if ev.hired_at is None:
                    blocked_future_outcomes += 1
                else:
                    hired_dt = parse_event_timestamp(ev.hired_at)
                    if hired_dt <= req_dt:
                        hire_count += 1
                    else:
                        blocked_future_outcomes += 1

        pit_hire_rate: float | None = None
        if apply_count > 0:
            pit_hire_rate = round(hire_count / apply_count, 6)

        avg_wage: float | None = None
        if wage_count > 0:
            avg_wage = round(wage_sum / wage_count, 2)

        return PitFeatureSnapshot(
            worker_id=worker_id,
            request_time=request_time,
            pit_apply_count=apply_count,
            pit_hire_count=hire_count,
            pit_hire_rate=pit_hire_rate,
            recent_30d_apply_count=recent_apply,
            avg_historical_wage=avg_wage,
            blocked_future_events=blocked_future_events,
            blocked_future_outcomes=blocked_future_outcomes,
            has_sufficient_history=apply_count >= 2,
        )

    @staticmethod
    def compare_snapshots(
        baseline: PitFeatureSnapshot,
        mutated: PitFeatureSnapshot,
    ) -> LeakageAuditResult:
        watched_fields = (
            "pit_apply_count",
            "pit_hire_count",
            "pit_hire_rate",
            "recent_30d_apply_count",
            "avg_historical_wage",
        )
        diffs = tuple(
            field_name
            for field_name in watched_fields
            if getattr(baseline, field_name) != getattr(mutated, field_name)
        )
        return LeakageAuditResult(
            worker_id=baseline.worker_id,
            request_time=baseline.request_time,
            invariant_preserved=len(diffs) == 0,
            baseline_snapshot=baseline,
            mutated_snapshot=mutated,
            diff_fields=diffs,
        )
