"""Service facade for realtime blue-collar worker and job feature frame parsing."""

from __future__ import annotations

from typing import Any

from job_feat_compat.worker_profile.contracts import (
    JobRawFrame,
    NormalizedJobProfile,
    NormalizedWorkerProfile,
    PairFeatureFrame,
    WorkerRawFrame,
)
from job_feat_compat.worker_profile.frame_encoder import WorkerFrameEncoder


class WorkerProfileService:
    """High-level entry point for encoding worker frames, job frames, and candidate pairs."""

    def __init__(self, policy: dict[str, Any] | None = None) -> None:
        self._encoder = WorkerFrameEncoder(policy=policy)

    def parse_worker(
        self,
        raw_payload: dict[str, Any],
        *,
        schema_version: str = "v2.0",
        request_time: str = "2026-10-15T10:00:00Z",
    ) -> NormalizedWorkerProfile:
        worker_id = str(raw_payload.get("worker_id", raw_payload.get("uid", "W-UNKNOWN")))
        frame = WorkerRawFrame(
            worker_id=worker_id,
            schema_version=str(raw_payload.get("schema_version", schema_version)),
            request_time=str(raw_payload.get("request_time", request_time)),
            payload=raw_payload,
        )
        return self._encoder.encode_worker(frame)

    def parse_job(
        self,
        raw_payload: dict[str, Any],
        *,
        schema_version: str = "v2.0",
    ) -> NormalizedJobProfile:
        job_id = str(raw_payload.get("job_id", raw_payload.get("jid", "J-UNKNOWN")))
        frame = JobRawFrame(
            job_id=job_id,
            schema_version=str(raw_payload.get("schema_version", schema_version)),
            payload=raw_payload,
        )
        return self._encoder.encode_job(frame)

    def build_pair_frame(
        self,
        worker_payload: dict[str, Any],
        job_payload: dict[str, Any],
        *,
        schema_version: str = "v2.0",
        request_time: str = "2026-10-15T10:00:00Z",
    ) -> PairFeatureFrame:
        worker = self.parse_worker(
            worker_payload,
            schema_version=schema_version,
            request_time=request_time,
        )
        job = self.parse_job(job_payload, schema_version=schema_version)
        return self._encoder.build_pair(worker, job)

    def build_batch_frames(
        self,
        pairs: list[tuple[dict[str, Any], dict[str, Any]]],
        *,
        schema_version: str = "v2.0",
        request_time: str = "2026-10-15T10:00:00Z",
    ) -> list[PairFeatureFrame]:
        return [
            self.build_pair_frame(
                worker_payload,
                job_payload,
                schema_version=schema_version,
                request_time=request_time,
            )
            for worker_payload, job_payload in pairs
        ]

    @staticmethod
    def summarize_frame_health(frames: list[PairFeatureFrame]) -> dict[str, Any]:
        if not frames:
            return {
                "pair_count": 0,
                "avg_missing_ratio": 0.0,
                "max_missing_ratio": 0.0,
                "cold_start_workers": 0,
                "cold_start_jobs": 0,
                "total_anomalies": 0,
            }
        missing_vals = [frame.missing_ratio for frame in frames]
        return {
            "pair_count": len(frames),
            "avg_missing_ratio": round(sum(missing_vals) / len(missing_vals), 4),
            "max_missing_ratio": round(max(missing_vals), 4),
            "cold_start_workers": sum(1 for frame in frames if frame.worker.is_cold_start),
            "cold_start_jobs": sum(1 for frame in frames if frame.job.is_cold_start_job),
            "total_anomalies": sum(frame.anomaly_count for frame in frames),
        }
