"""Service facade for cold-start imputation, Welford scaling (TRAP-32), and digest cache guard (TRAP-54)."""

from __future__ import annotations

import hashlib
from typing import Any

from job_feat_compat.core.compat_ledger import CompatLedger
from job_feat_compat.leakage_shield.contracts import PitFeatureSnapshot
from job_feat_compat.missing_imputer.contracts import (
    CacheResolutionTrace,
    CohortStatSummary,
    ImputedFeatureVector,
    WelfordStats,
)
from job_feat_compat.missing_imputer.welford_imputer import (
    HierarchicalWelfordImputer,
    WelfordAccumulator,
)
from job_feat_compat.version_bridge.service import VersionBridgeService
from job_feat_compat.worker_profile.contracts import PairFeatureFrame


class MissingImputerService:
    """Fits group priors + Welford scalers and caches aligned feature vectors by version+config digest."""

    def __init__(
        self,
        ledger: CompatLedger,
        policy: dict[str, Any] | None = None,
        version_bridge: VersionBridgeService | None = None,
    ) -> None:
        self._ledger = ledger
        self._imputer = HierarchicalWelfordImputer(policy=policy)
        self._version_bridge = version_bridge
        self._summary: CohortStatSummary | None = None

    @staticmethod
    def compute_welford_stats(
        feature_name: str,
        values: list[float],
        *,
        zero_variance_floor: float = 1e-6,
    ) -> WelfordStats:
        acc = WelfordAccumulator(feature_name, zero_variance_floor=zero_variance_floor)
        acc.update_many(values)
        return acc.snapshot()

    def combined_config_digest(self, bridge_config_digest: str) -> str:
        raw = f"{bridge_config_digest}:{self._imputer.config_digest()}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def fit_cohort_stats(
        self,
        frames: list[PairFeatureFrame],
        pit_snapshots: dict[str, PitFeatureSnapshot] | None = None,
    ) -> CohortStatSummary:
        pit_map = pit_snapshots or {}
        records: list[dict[str, Any]] = []
        for frame in frames:
            pit_key = f"{frame.worker.worker_id}@{frame.worker.request_time}"
            pit = pit_map.get(pit_key) or pit_map.get(frame.worker.worker_id)
            feat = dict(frame.raw_numeric_features)
            feat["pit_hire_rate"] = None if pit is None else pit.pit_hire_rate
            records.append(
                {
                    "trade": frame.worker.trade,
                    "city": frame.worker.city,
                    "features": feat,
                }
            )
        self._summary = self._imputer.fit(records)
        return self._summary

    def current_summary(self) -> CohortStatSummary | None:
        return self._summary

    def _resolve_active_stamp(
        self,
        bridge_version: str | None,
        bridge_config_digest: str | None,
        at_time: str,
    ) -> tuple[str, str]:
        if bridge_version is not None and bridge_config_digest is not None:
            return bridge_version, self.combined_config_digest(bridge_config_digest)
        if self._version_bridge is not None:
            v_stamp, b_digest = self._version_bridge.active_version_stamp(at_time=at_time)
            return v_stamp, self.combined_config_digest(b_digest)
        return "v2.0", self.combined_config_digest("default")

    def transform_pair(
        self,
        frame: PairFeatureFrame,
        pit_snapshot: PitFeatureSnapshot | None = None,
        *,
        bridge_version: str | None = None,
        bridge_config_digest: str | None = None,
        use_cache: bool = True,
    ) -> ImputedFeatureVector:
        active_ver, active_digest = self._resolve_active_stamp(
            bridge_version,
            bridge_config_digest,
            frame.worker.request_time,
        )
        cache_key = f"pair::{frame.worker.worker_id}::{frame.job.job_id}"
        stale_rejected = False
        cached_ver: str | None = None
        cached_digest: str | None = None

        if use_cache:
            cached = self._ledger.get_cached_frame(cache_key)
            if cached is not None:
                cached_ver = cached["bridge_version"]
                cached_digest = cached["config_digest"]
                if cached_ver == active_ver and cached_digest == active_digest:
                    trace = CacheResolutionTrace(
                        cache_key=cache_key,
                        cache_hit=True,
                        stale_cache_rejected=False,
                        cached_bridge_version=cached_ver,
                        cached_config_digest=cached_digest,
                        active_bridge_version=active_ver,
                        active_config_digest=active_digest,
                    )
                    return ImputedFeatureVector.from_cached_payload(cached["payload"], trace)
                stale_rejected = True

        raw_features = dict(frame.raw_numeric_features)
        raw_features["pit_hire_rate"] = None if pit_snapshot is None else pit_snapshot.pit_hire_rate
        imputed, standardized, imputed_fields, sources, zero_var_fields = (
            self._imputer.impute_and_standardize(
                trade=frame.worker.trade,
                city=frame.worker.city,
                raw_features=raw_features,
            )
        )
        missing_count = sum(1 for val in raw_features.values() if val is None)
        missing_ratio = round(missing_count / max(len(raw_features), 1), 4)

        trace = CacheResolutionTrace(
            cache_key=cache_key,
            cache_hit=False,
            stale_cache_rejected=stale_rejected,
            cached_bridge_version=cached_ver,
            cached_config_digest=cached_digest,
            active_bridge_version=active_ver,
            active_config_digest=active_digest,
        )
        vector = ImputedFeatureVector(
            pair_id=frame.pair_id,
            worker_id=frame.worker.worker_id,
            job_id=frame.job.job_id,
            trade=frame.worker.trade,
            city=frame.worker.city,
            bridge_version=active_ver,
            config_digest=active_digest,
            imputed_values=imputed,
            standardized_values=standardized,
            imputed_fields=imputed_fields,
            imputation_sources=sources,
            zero_variance_guarded_fields=zero_var_fields,
            missing_ratio=missing_ratio,
            trade_similarity=frame.trade_similarity,
            cert_coverage=frame.cert_coverage,
            shift_match=frame.shift_match,
            city_match=frame.city_match,
            pit_apply_count=0 if pit_snapshot is None else pit_snapshot.pit_apply_count,
            blocked_future_events=0 if pit_snapshot is None else pit_snapshot.blocked_future_events,
            anomaly_count=frame.anomaly_count,
            cache_trace=trace,
        )
        if use_cache:
            self._ledger.put_cached_frame(
                cache_key=cache_key,
                worker_id=frame.worker.worker_id,
                job_id=frame.job.job_id,
                bridge_version=active_ver,
                config_digest=active_digest,
                payload=vector.to_dict(),
            )
        return vector

    def transform_batch(
        self,
        frames: list[PairFeatureFrame],
        pit_snapshots: dict[str, PitFeatureSnapshot] | None = None,
        *,
        bridge_version: str | None = None,
        bridge_config_digest: str | None = None,
        use_cache: bool = True,
    ) -> list[ImputedFeatureVector]:
        pit_map = pit_snapshots or {}
        results: list[ImputedFeatureVector] = []
        for frame in frames:
            pit_key = f"{frame.worker.worker_id}@{frame.worker.request_time}"
            pit = pit_map.get(pit_key) or pit_map.get(frame.worker.worker_id)
            results.append(
                self.transform_pair(
                    frame,
                    pit,
                    bridge_version=bridge_version,
                    bridge_config_digest=bridge_config_digest,
                    use_cache=use_cache,
                )
            )
        return results
