"""M6: Automatic feature degrade switch with optimistic locking and regional urgent fallback."""

from job_feat_compat.degrade_switch.contracts import (
    MODE_FULL_MODEL,
    MODE_REGIONAL_FLOOR,
    MODE_SKILL_RULE,
    VALID_DEGRADE_MODES,
    DegradeSwitchState,
    FallbackRecommendationItem,
    RoutedRecommendationSheet,
)
from job_feat_compat.degrade_switch.service import DegradeSwitchService

__all__ = [
    "DegradeSwitchService",
    "DegradeSwitchState",
    "FallbackRecommendationItem",
    "MODE_FULL_MODEL",
    "MODE_REGIONAL_FLOOR",
    "MODE_SKILL_RULE",
    "RoutedRecommendationSheet",
    "VALID_DEGRADE_MODES",
]
