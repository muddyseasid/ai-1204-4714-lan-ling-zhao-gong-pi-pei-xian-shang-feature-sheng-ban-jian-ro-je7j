"""Blue-collar recruitment online feature schema compatibility and cold-start fallback engine."""

from job_feat_compat.core.compat_ledger import CompatLedger, OptimisticLockError

__version__ = "1.0.0"

__all__ = [
    "CompatLedger",
    "OptimisticLockError",
    "__version__",
]
