"""Automatic degrade switch decision engine and three-tier fallback recommendation router."""

from __future__ import annotations

from typing import Any

from job_feat_compat.degrade_switch.contracts import (
    MODE_FULL_MODEL,
    MODE_REGIONAL_FLOOR,
    MODE_SKILL_RULE,
    VALID_DEGRADE_MODES,
    FallbackRecommendationItem,
)
from job_feat_compat.match_predictor.contracts import MatchPrediction
from job_feat_compat.missing_imputer.contracts import ImputedFeatureVector
from job_feat_compat.worker_profile.contracts import PairFeatureFrame


class DegradeFallbackRouter:
    """Routes recommendations across FULL_MODEL, SKILL_RULE_FALLBACK, and REGIONAL_URGENT_FLOOR."""

    def __init__(self, policy: dict[str, Any] | None = None) -> None:
        cfg = policy or {}
        thresholds = cfg.get("degrade_thresholds", {})
        self.skill_rule_missing_ratio = float(thresholds.get("skill_rule_missing_ratio", 0.35))
        self.regional_floor_missing_ratio = float(thresholds.get("regional_floor_missing_ratio", 0.65))
        self.ood_ratio_trigger = float(thresholds.get("ood_ratio_trigger", 0.40))
        self.regional_urgent_jobs: dict[str, list[dict[str, Any]]] = cfg.get(
            "regional_urgent_jobs",
            {
                "default": [
                    {
                        "job_id": "URG-CN-01",
                        "trade": "general_labor",
                        "title": "周边制造园区直招普工",
                        "offered_monthly_wage": 5600.0,
                        "city": "national",
                        "urgency_level": 4,
                    }
                ]
            },
        )

    def decide_mode(
        self,
        *,
        avg_missing_ratio: float,
        ood_ratio: float,
        source_available: bool,
        manual_override_mode: str | None = None,
    ) -> tuple[str, str]:
        if manual_override_mode is not None:
            if manual_override_mode not in VALID_DEGRADE_MODES:
                raise ValueError(f"Unsupported degrade mode: {manual_override_mode}")
            return manual_override_mode, f"manual_override:{manual_override_mode}"

        if not source_available:
            return MODE_REGIONAL_FLOOR, "online_feature_source_unavailable"
        if avg_missing_ratio >= self.regional_floor_missing_ratio:
            return (
                MODE_REGIONAL_FLOOR,
                f"missing_ratio={avg_missing_ratio:.3f}>={self.regional_floor_missing_ratio:.2f}",
            )
        if avg_missing_ratio >= self.skill_rule_missing_ratio:
            return (
                MODE_SKILL_RULE,
                f"missing_ratio={avg_missing_ratio:.3f}>={self.skill_rule_missing_ratio:.2f}",
            )
        if ood_ratio >= self.ood_ratio_trigger:
            return (
                MODE_SKILL_RULE,
                f"ood_ratio={ood_ratio:.3f}>={self.ood_ratio_trigger:.2f}",
            )
        return MODE_FULL_MODEL, "healthy_feature_stream"

    @staticmethod
    def _skill_rule_score(vector: ImputedFeatureVector) -> float:
        score = (
            0.42 * vector.trade_similarity
            + 0.33 * vector.cert_coverage
            + 0.15 * vector.city_match
            + 0.10 * vector.shift_match
        )
        return round(max(0.0, min(1.0, score)), 6)

    def build_recommendations(
        self,
        *,
        active_mode: str,
        frames: list[PairFeatureFrame],
        vectors: list[ImputedFeatureVector],
        predictions: list[MatchPrediction],
    ) -> tuple[FallbackRecommendationItem, ...]:
        frame_by_pair = {f.pair_id: f for f in frames}
        vec_by_pair = {v.pair_id: v for v in vectors}

        if active_mode == MODE_REGIONAL_FLOOR:
            return self._build_regional_floor(frames)

        draft: list[FallbackRecommendationItem] = []
        if active_mode == MODE_SKILL_RULE:
            for vec in vectors:
                frame = frame_by_pair.get(vec.pair_id)
                title = frame.job.title if frame else f"{vec.trade}-job"
                score = self._skill_rule_score(vec)
                pred = next((p for p in predictions if p.pair_id == vec.pair_id), None)
                draft.append(
                    FallbackRecommendationItem(
                        rank=0,
                        worker_id=vec.worker_id,
                        job_id=vec.job_id,
                        title=title,
                        trade=vec.trade,
                        city=vec.city,
                        final_score=score,
                        route_source=MODE_SKILL_RULE,
                        ood_rejected=bool(pred.ood_rejected) if pred else False,
                        reason="skill_rule_trade_cert_match",
                    )
                )
        else:
            for pred in predictions:
                frame = frame_by_pair.get(pred.pair_id)
                vec = vec_by_pair.get(pred.pair_id)
                title = frame.job.title if frame else f"{pred.trade}-job"
                if pred.ood_rejected and vec is not None:
                    rule_score = round(self._skill_rule_score(vec) * 0.72, 6)
                    draft.append(
                        FallbackRecommendationItem(
                            rank=0,
                            worker_id=pred.worker_id,
                            job_id=pred.job_id,
                            title=title,
                            trade=pred.trade,
                            city=pred.city,
                            final_score=rule_score,
                            route_source="OOD_SKILL_FALLBACK",
                            ood_rejected=True,
                            reason="ood_rejected:" + ",".join(pred.ood_reasons),
                        )
                    )
                else:
                    draft.append(
                        FallbackRecommendationItem(
                            rank=0,
                            worker_id=pred.worker_id,
                            job_id=pred.job_id,
                            title=title,
                            trade=pred.trade,
                            city=pred.city,
                            final_score=pred.calibrated_probability,
                            route_source=MODE_FULL_MODEL,
                            ood_rejected=False,
                            reason="calibrated_full_model",
                        )
                    )

        draft.sort(
            key=lambda item: (
                item.ood_rejected,
                -round(item.final_score, 12),
                item.worker_id,
                item.job_id,
            )
        )
        return tuple(
            FallbackRecommendationItem(
                rank=idx + 1,
                worker_id=item.worker_id,
                job_id=item.job_id,
                title=item.title,
                trade=item.trade,
                city=item.city,
                final_score=item.final_score,
                route_source=item.route_source,
                ood_rejected=item.ood_rejected,
                reason=item.reason,
            )
            for idx, item in enumerate(draft)
        )

    def _build_regional_floor(
        self,
        frames: list[PairFeatureFrame],
    ) -> tuple[FallbackRecommendationItem, ...]:
        seen_workers: dict[str, tuple[str, str]] = {}
        for frame in frames:
            if frame.worker.worker_id not in seen_workers:
                seen_workers[frame.worker.worker_id] = (frame.worker.city, frame.worker.trade)
        if not seen_workers:
            seen_workers["W-COLD-DEFAULT"] = ("default", "general_labor")

        items: list[FallbackRecommendationItem] = []
        rank_counter = 1
        for worker_id, (city, trade) in sorted(seen_workers.items()):
            pool = self.regional_urgent_jobs.get(city) or self.regional_urgent_jobs.get("default", [])
            for job in pool:
                trade_bonus = 0.12 if job.get("trade") == trade else 0.0
                base_score = 0.50 + 0.06 * float(job.get("urgency_level", 4)) + trade_bonus
                items.append(
                    FallbackRecommendationItem(
                        rank=rank_counter,
                        worker_id=worker_id,
                        job_id=str(job["job_id"]),
                        title=str(job.get("title", "区域急招保底岗位")),
                        trade=str(job.get("trade", "general_labor")),
                        city=str(job.get("city", city)),
                        final_score=round(min(0.95, base_score), 6),
                        route_source=MODE_REGIONAL_FLOOR,
                        ood_rejected=False,
                        reason=f"regional_urgent_floor:{city}",
                    )
                )
                rank_counter += 1
        return tuple(items)
