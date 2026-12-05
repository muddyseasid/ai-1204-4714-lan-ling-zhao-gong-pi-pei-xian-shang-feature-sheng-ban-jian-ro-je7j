"""Service facade for SQLite-backed Point-in-Time historical feature extraction."""

from __future__ import annotations

from typing import Any

from job_feat_compat.core.compat_ledger import CompatLedger
from job_feat_compat.leakage_shield.contracts import (
    HireEventRecord,
    LeakageAuditResult,
    PitFeatureSnapshot,
)
from job_feat_compat.leakage_shield.pit_guard import PitLeakageGuard
from job_feat_compat.worker_profile.contracts import NormalizedWorkerProfile


class LeakageShieldService:
    """Ingests application/hire logs and serves leak-free PIT features per request timestamp."""

    def __init__(
        self,
        ledger: CompatLedger,
        *,
        lookback_days: int = 365,
        recent_window_days: int = 30,
    ) -> None:
        self._ledger = ledger
        self._guard = PitLeakageGuard(
            lookback_days=lookback_days,
            recent_window_days=recent_window_days,
        )

    def ingest_hire_events(self, events: list[dict[str, Any]]) -> int:
        return self._ledger.record_hire_events(events)

    def _load_worker_events(self, worker_id: str) -> list[HireEventRecord]:
        rows = self._ledger.fetch_worker_events(worker_id)
        return [
            HireEventRecord(
                event_id=row["event_id"],
                worker_id=row["worker_id"],
                job_id=row["job_id"],
                trade=row["trade"],
                city=row["city"],
                applied_at=row["applied_at"],
                hired_at=row["hired_at"],
                outcome=row["outcome"],
                offered_monthly_wage=float(row["offered_monthly_wage"]),
            )
            for row in rows
        ]

    def extract_pit_features(self, worker_id: str, request_time: str) -> PitFeatureSnapshot:
        events = self._load_worker_events(worker_id)
        return self._guard.aggregate_as_of(worker_id, request_time, events)

    def extract_for_profile(self, worker: NormalizedWorkerProfile) -> PitFeatureSnapshot:
        return self.extract_pit_features(worker.worker_id, worker.request_time)

    def extract_batch_pit_features(
        self,
        workers: list[NormalizedWorkerProfile],
    ) -> dict[str, PitFeatureSnapshot]:
        snapshots: dict[str, PitFeatureSnapshot] = {}
        for worker in workers:
            key = f"{worker.worker_id}@{worker.request_time}"
            if key not in snapshots:
                snapshots[key] = self.extract_pit_features(worker.worker_id, worker.request_time)
        return snapshots

    def verify_future_mutation_invariance(
        self,
        worker_id: str,
        request_time: str,
        future_events: list[dict[str, Any]],
    ) -> LeakageAuditResult:
        baseline = self.extract_pit_features(worker_id, request_time)
        self.ingest_hire_events(future_events)
        mutated = self.extract_pit_features(worker_id, request_time)
        return self._guard.compare_snapshots(baseline, mutated)
