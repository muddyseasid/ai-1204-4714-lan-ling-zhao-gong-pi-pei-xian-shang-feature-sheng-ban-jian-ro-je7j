"""Numerically stable Welford online standardizer (TRAP-32) and cold-start hierarchical imputer."""

from __future__ import annotations

import hashlib
import json
import math
from statistics import median
from typing import Any

from job_feat_compat.missing_imputer.contracts import CohortStatSummary, WelfordStats

STANDARDIZED_FEATURES: tuple[str, ...] = (
    "expected_monthly_wage",
    "offered_monthly_wage",
    "years_experience",
    "min_years_experience",
    "reliability_score",
    "commute_distance_km",
    "wage_gap_ratio",
    "pit_hire_rate",
)

GLOBAL_FALLBACK_PRIORS: dict[str, float] = {
    "expected_monthly_wage": 6200.0,
    "offered_monthly_wage": 6400.0,
    "years_experience": 2.0,
    "min_years_experience": 1.0,
    "reliability_score": 0.78,
    "commute_distance_km": 12.0,
    "wage_gap_ratio": 0.0,
    "pit_hire_rate": 0.32,
}


class WelfordAccumulator:
    """Single-pass Welford online mean/variance estimator immune to large-offset cancellation."""

    def __init__(self, feature_name: str, zero_variance_floor: float = 1e-6) -> None:
        self.feature_name = feature_name
        self.zero_variance_floor = float(zero_variance_floor)
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0

    def update(self, value: float) -> None:
        if math.isnan(value) or math.isinf(value):
            return
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        delta2 = value - self.mean
        self.m2 += delta * delta2

    def update_many(self, values: list[float]) -> None:
        for val in values:
            self.update(val)

    def snapshot(self) -> WelfordStats:
        if self.count == 0:
            return WelfordStats(
                feature_name=self.feature_name,
                count=0,
                mean=0.0,
                variance=0.0,
                std=0.0,
                is_zero_variance=True,
            )
        variance = max(0.0, self.m2 / self.count)
        std = math.sqrt(variance)
        is_zero_var = std <= self.zero_variance_floor
        return WelfordStats(
            feature_name=self.feature_name,
            count=self.count,
            mean=self.mean,
            variance=variance,
            std=0.0 if is_zero_var else std,
            is_zero_variance=is_zero_var,
        )


class HierarchicalWelfordImputer:
    """Imputes cold-start nulls via (trade, city) -> trade -> prior hierarchy and Welford z-scores."""

    def __init__(self, policy: dict[str, Any] | None = None) -> None:
        cfg = (policy or {}).get("imputation", {})
        self.strategy = str(cfg.get("strategy", "trade_region_hierarchical_median"))
        self.zero_variance_floor = float(cfg.get("zero_variance_floor", 1e-6))
        self.trade_priors: dict[str, dict[str, float]] = {
            trade: {k: float(v) for k, v in vals.items()}
            for trade, vals in cfg.get("default_priors", {}).items()
        }
        self._group_medians: dict[str, dict[str, float]] = {}
        self._feature_stats: dict[str, WelfordStats] = {}
        self._cohort_size = 0

    def config_digest(self) -> str:
        payload = {
            "strategy": self.strategy,
            "zero_variance_floor": self.zero_variance_floor,
            "trade_priors": self.trade_priors,
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]

    def fit(self, records: list[dict[str, Any]]) -> CohortStatSummary:
        self._cohort_size = len(records)
        grouped_values: dict[str, dict[str, list[float]]] = {}
        accumulators = {
            fname: WelfordAccumulator(fname, self.zero_variance_floor)
            for fname in STANDARDIZED_FEATURES
        }

        for rec in records:
            trade = str(rec.get("trade", "general_labor"))
            city = str(rec.get("city", "unknown"))
            keys = (f"{trade}::{city}", f"{trade}::*", "*::*")
            features = rec.get("features", {})
            for fname in STANDARDIZED_FEATURES:
                raw_val = features.get(fname)
                if raw_val is None:
                    continue
                val = float(raw_val)
                if math.isnan(val) or math.isinf(val):
                    continue
                accumulators[fname].update(val)
                for gkey in keys:
                    grouped_values.setdefault(gkey, {}).setdefault(fname, []).append(val)

        self._group_medians = {
            gkey: {fname: round(float(median(vals)), 6) for fname, vals in fmap.items() if vals}
            for gkey, fmap in grouped_values.items()
        }
        self._feature_stats = {fname: acc.snapshot() for fname, acc in accumulators.items()}
        return CohortStatSummary(
            cohort_size=self._cohort_size,
            feature_stats=dict(self._feature_stats),
            group_medians={k: dict(v) for k, v in self._group_medians.items()},
            imputer_digest=self.config_digest(),
        )

    def resolve_missing_value(self, feature_name: str, trade: str, city: str) -> tuple[float, str]:
        tc_key = f"{trade}::{city}"
        if tc_key in self._group_medians and feature_name in self._group_medians[tc_key]:
            return self._group_medians[tc_key][feature_name], f"cohort:{tc_key}"
        t_key = f"{trade}::*"
        if t_key in self._group_medians and feature_name in self._group_medians[t_key]:
            return self._group_medians[t_key][feature_name], f"cohort:{t_key}"
        if trade in self.trade_priors and feature_name in self.trade_priors[trade]:
            return self.trade_priors[trade][feature_name], f"prior:{trade}"
        if "*::*" in self._group_medians and feature_name in self._group_medians["*::*"]:
            return self._group_medians["*::*"][feature_name], "cohort:global"
        return GLOBAL_FALLBACK_PRIORS.get(feature_name, 0.0), "prior:global_fallback"

    def standardize_value(self, feature_name: str, value: float) -> tuple[float, bool]:
        stats = self._feature_stats.get(feature_name)
        if stats is None or stats.count == 0 or stats.is_zero_variance or stats.std <= self.zero_variance_floor:
            return 0.0, True
        z_val = (value - stats.mean) / stats.std
        return round(z_val, 6), False

    def impute_and_standardize(
        self,
        *,
        trade: str,
        city: str,
        raw_features: dict[str, float | None],
    ) -> tuple[dict[str, float], dict[str, float], tuple[str, ...], dict[str, str], tuple[str, ...]]:
        imputed: dict[str, float] = {}
        imputed_fields: list[str] = []
        sources: dict[str, str] = {}

        for fname in STANDARDIZED_FEATURES:
            if fname == "wage_gap_ratio":
                continue
            raw_val = raw_features.get(fname)
            if raw_val is None or math.isnan(float(raw_val)) or math.isinf(float(raw_val)):
                fill_val, src = self.resolve_missing_value(fname, trade, city)
                imputed[fname] = round(fill_val, 6)
                imputed_fields.append(fname)
                sources[fname] = src
            else:
                imputed[fname] = round(float(raw_val), 6)
                sources[fname] = "observed"

        if raw_features.get("wage_gap_ratio") is not None:
            imputed["wage_gap_ratio"] = round(float(raw_features["wage_gap_ratio"]), 6)
            sources["wage_gap_ratio"] = "observed"
        else:
            exp_wage = max(imputed["expected_monthly_wage"], 1.0)
            off_wage = imputed["offered_monthly_wage"]
            imputed["wage_gap_ratio"] = round((off_wage - exp_wage) / exp_wage, 6)
            imputed_fields.append("wage_gap_ratio")
            sources["wage_gap_ratio"] = "derived_from_imputed_wages"

        standardized: dict[str, float] = {}
        zero_var_fields: list[str] = []
        for fname in STANDARDIZED_FEATURES:
            z_val, guarded = self.standardize_value(fname, imputed[fname])
            standardized[fname] = z_val
            if guarded:
                zero_var_fields.append(fname)

        return (
            imputed,
            standardized,
            tuple(sorted(set(imputed_fields))),
            sources,
            tuple(sorted(set(zero_var_fields))),
        )
