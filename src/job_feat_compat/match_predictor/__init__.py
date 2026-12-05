"""M5: Calibrated worker-job match scoring with OOD rejection and batch invariance."""

from job_feat_compat.match_predictor.contracts import (
    BatchInvarianceCheck,
    CalibrationConfig,
    CalibrationMetrics,
    MatchPrediction,
)
from job_feat_compat.match_predictor.service import MatchPredictorService

__all__ = [
    "BatchInvarianceCheck",
    "CalibrationConfig",
    "CalibrationMetrics",
    "MatchPrediction",
    "MatchPredictorService",
]
