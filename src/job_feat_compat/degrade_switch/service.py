"""Service facade for persistent degrade switch state (TRAP-26) and fallback recommendation routing."""

from __future__ import annotations

from typing import Any

from job_feat_compat.core.compat_ledger import CompatLedger
from job_feat_compat.degrade_switch.contracts import (
    MODE_FULL_MODEL,
    VALID_DEGRADE_MODES,
    DegradeSwitchState,
    RoutedRecommendationSheet,
)
from job_feat_compat.degrade_switch.fallback_router import DegradeFallbackRouter
from job_feat_compat.match_predictor.contracts import MatchPrediction
from job_feat_compat.missing_imputer.contracts import ImputedFeatureVector
from job_feat_compat.worker_profile.contracts import PairFeatureFrame


class DegradeSwitchService:
    """Persists degrade switch states in SQLite WAL with optimistic locking and routes fallback orders."""

    def __init__(self, ledger: CompatLedger, policy: dict[str, Any] | None = None) -> None:
        self._ledger = ledger
        self._router = DegradeFallbackRouter(policy=policy)

    @staticmethod
    def _row_to_state(row: dict[str, Any]) -> DegradeSwitchState:
        return DegradeSwitchState(
            scope_key=row["scope_key"],
            active_mode=row["active_mode"],
            reason=row["reason"],
            missing_ratio=float(row["missing_ratio"]),
            source_available=bool(row["source_available"]),
            manual_override=bool(row["manual_override"]),
            lock_version=int(row["lock_version"]),
            updated_at=row["updated_at"],
        )

    def get_state(self, scope_key: str = "global") -> DegradeSwitchState:
        existing = self._ledger.get_degrade_state(scope_key)
        if existing is None:
            saved = self._ledger.save_degrade_state(
                scope_key=scope_key,
                active_mode=MODE_FULL_MODEL,
                reason="initialized_default",
                missing_ratio=0.0,
                source_available=True,
                manual_override=False,
                expected_lock_version=0,
            )
            return self._row_to_state(saved)
        return self._row_to_state(existing)

    def toggle_switch(
        self,
        *,
        target_mode: str,
        reason: str,
        expected_lock_version: int,
        scope_key: str = "global",
        manual_override: bool = True,
        source_available: bool = True,
        missing_ratio: float = 0.0,
    ) -> DegradeSwitchState:
        if target_mode not in VALID_DEGRADE_MODES:
            raise ValueError(f"Invalid degrade mode '{target_mode}', expected one of {VALID_DEGRADE_MODES}")
        saved = self._ledger.save_degrade_state(
            scope_key=scope_key,
            active_mode=target_mode,
            reason=reason,
            missing_ratio=missing_ratio,
            source_available=source_available,
            manual_override=manual_override,
            expected_lock_version=expected_lock_version,
        )
        return self._row_to_state(saved)

    def clear_manual_override(
        self,
        *,
        expected_lock_version: int,
        scope_key: str = "global",
    ) -> DegradeSwitchState:
        saved = self._ledger.save_degrade_state(
            scope_key=scope_key,
            active_mode=MODE_FULL_MODEL,
            reason="manual_override_cleared",
            missing_ratio=0.0,
            source_available=True,
            manual_override=False,
            expected_lock_version=expected_lock_version,
        )
        return self._row_to_state(saved)

    def evaluate_and_route(
        self,
        *,
        frames: list[PairFeatureFrame],
        vectors: list[ImputedFeatureVector],
        predictions: list[MatchPrediction],
        source_available: bool = True,
        scope_key: str = "global",
    ) -> RoutedRecommendationSheet:
        current = self.get_state(scope_key)
        avg_missing = (
            round(sum(v.missing_ratio for v in vectors) / len(vectors), 4) if vectors else 1.0
        )
        ood_count = sum(1 for p in predictions if p.ood_rejected)
        ood_ratio = round(ood_count / len(predictions), 4) if predictions else 0.0

        manual_mode = current.active_mode if current.manual_override else None
        decided_mode, reason = self._router.decide_mode(
            avg_missing_ratio=avg_missing,
            ood_ratio=ood_ratio,
            source_available=source_available,
            manual_override_mode=manual_mode,
        )

        if not current.manual_override:
            updated = self._ledger.save_degrade_state(
                scope_key=scope_key,
                active_mode=decided_mode,
                reason=reason,
                missing_ratio=avg_missing,
                source_available=source_available,
                manual_override=False,
                expected_lock_version=current.lock_version,
            )
            state = self._row_to_state(updated)
        else:
            state = current

        recommendations = self._router.build_recommendations(
            active_mode=state.active_mode,
            frames=frames,
            vectors=vectors,
            predictions=predictions,
        )
        bridge_ver = vectors[0].bridge_version if vectors else "unknown"
        cfg_digest = vectors[0].config_digest if vectors else "unknown"
        return RoutedRecommendationSheet(
            scope_key=scope_key,
            active_mode=state.active_mode,
            switch_lock_version=state.lock_version,
            reason=state.reason,
            bridge_version=bridge_ver,
            config_digest=cfg_digest,
            avg_missing_ratio=avg_missing,
            ood_count=ood_count,
            recommendations=recommendations,
        )
