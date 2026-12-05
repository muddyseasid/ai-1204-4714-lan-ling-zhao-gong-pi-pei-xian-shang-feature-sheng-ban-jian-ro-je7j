"""M2: Feature schema upgrade bridge registry with overlap detection and optimistic locking."""

from job_feat_compat.version_bridge.contracts import (
    BridgedPayloadResult,
    BridgeRegistrationOutcome,
    SchemaBridgeSpec,
    WindowOverlapConflict,
)
from job_feat_compat.version_bridge.service import VersionBridgeService

__all__ = [
    "BridgedPayloadResult",
    "BridgeRegistrationOutcome",
    "SchemaBridgeSpec",
    "VersionBridgeService",
    "WindowOverlapConflict",
]
