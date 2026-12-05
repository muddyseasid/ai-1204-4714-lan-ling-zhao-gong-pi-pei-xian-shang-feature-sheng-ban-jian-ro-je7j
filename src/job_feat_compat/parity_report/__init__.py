"""M7: Dual-version feature alignment parity auditor and empty-positive safe metrics."""

from job_feat_compat.parity_report.contracts import (
    STATE_EMPTY_COHORT,
    STATE_EMPTY_POSITIVE,
    STATE_OK,
    PairAlignmentDiff,
    ParityAuditReceipt,
    SafeCohortMetrics,
)
from job_feat_compat.parity_report.service import ParityReportService

__all__ = [
    "PairAlignmentDiff",
    "ParityAuditReceipt",
    "ParityReportService",
    "STATE_EMPTY_COHORT",
    "STATE_EMPTY_POSITIVE",
    "STATE_OK",
    "SafeCohortMetrics",
]
