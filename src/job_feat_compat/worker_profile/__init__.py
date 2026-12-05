"""M1: Worker & job realtime feature frame parsing, anomaly isolation, and vectorization."""

from job_feat_compat.worker_profile.contracts import (
    CANONICAL_CERTS,
    CANONICAL_TRADES,
    AnomalyFlag,
    JobRawFrame,
    NormalizedJobProfile,
    NormalizedWorkerProfile,
    PairFeatureFrame,
    WorkerRawFrame,
)
from job_feat_compat.worker_profile.service import WorkerProfileService

__all__ = [
    "CANONICAL_CERTS",
    "CANONICAL_TRADES",
    "AnomalyFlag",
    "JobRawFrame",
    "NormalizedJobProfile",
    "NormalizedWorkerProfile",
    "PairFeatureFrame",
    "WorkerProfileService",
    "WorkerRawFrame",
]
