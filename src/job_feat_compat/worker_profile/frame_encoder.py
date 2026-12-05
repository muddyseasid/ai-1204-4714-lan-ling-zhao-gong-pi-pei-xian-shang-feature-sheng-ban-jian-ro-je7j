"""Domain encoder for blue-collar worker/job realtime feature frames and anomaly isolation."""

from __future__ import annotations

import math
from typing import Any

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

TRADE_ALIASES: dict[str, str] = {
    "electrician": "electrician",
    "电工": "electrician",
    "维修电工": "electrician",
    "低压电工": "electrician",
    "welder": "welder",
    "焊工": "welder",
    "氩弧焊": "welder",
    "二保焊": "welder",
    "forklift": "forklift",
    "叉车": "forklift",
    "叉车工": "forklift",
    "assembly": "assembly",
    "装配工": "assembly",
    "产线普工": "assembly",
    "流水线": "assembly",
    "warehouse": "warehouse",
    "仓管": "warehouse",
    "分拣员": "warehouse",
    "理货员": "warehouse",
    "courier": "courier",
    "配送员": "courier",
    "快递员": "courier",
    "骑手": "courier",
    "general_labor": "general_labor",
    "普工": "general_labor",
    "杂工": "general_labor",
}

CERT_ALIASES: dict[str, str] = {
    "low_voltage_electrician": "low_voltage_electrician",
    "低压电工证": "low_voltage_electrician",
    "lv_elec": "low_voltage_electrician",
    "high_voltage_electrician": "high_voltage_electrician",
    "高压电工证": "high_voltage_electrician",
    "hv_elec": "high_voltage_electrician",
    "welding_permit": "welding_permit",
    "焊工证": "welding_permit",
    "特种作业焊工证": "welding_permit",
    "forklift_n1": "forklift_n1",
    "叉车证": "forklift_n1",
    "n1": "forklift_n1",
    "health_card": "health_card",
    "健康证": "health_card",
    "driver_c1": "driver_c1",
    "c1驾照": "driver_c1",
    "c1": "driver_c1",
}

SHIFT_ALIASES: dict[str, str] = {
    "day": "day",
    "白班": "day",
    "长白班": "day",
    "night": "night",
    "夜班": "night",
    "rotational": "rotational",
    "两班倒": "rotational",
    "倒班": "rotational",
    "any": "any",
    "不限": "any",
}

TRADE_AFFINITY: dict[tuple[str, str], float] = {
    ("electrician", "welder"): 0.42,
    ("forklift", "warehouse"): 0.65,
    ("assembly", "warehouse"): 0.52,
    ("assembly", "general_labor"): 0.70,
    ("warehouse", "general_labor"): 0.68,
    ("courier", "warehouse"): 0.45,
}


class WorkerFrameEncoder:
    """Parses realtime worker/job frames, isolates corrupted fields, and emits canonical vectors."""

    def __init__(self, policy: dict[str, Any] | None = None) -> None:
        cfg = policy or {}
        wage_cfg = cfg.get("wage_bounds_cny", {})
        dist_cfg = cfg.get("distance_bounds_km", {})
        self.min_monthly_wage = float(wage_cfg.get("min_monthly", 1800.0))
        self.max_monthly_wage = float(wage_cfg.get("max_monthly", 35000.0))
        self.min_distance_km = float(dist_cfg.get("min_km", 0.0))
        self.max_distance_km = float(dist_cfg.get("max_km", 120.0))

    def normalize_trade(self, raw_trade: Any, anomalies: list[AnomalyFlag]) -> str:
        if raw_trade is None or str(raw_trade).strip() == "":
            anomalies.append(AnomalyFlag("trade", "MISSING_TRADE", raw_trade, "fallback to general_labor"))
            return "general_labor"
        key = str(raw_trade).strip().lower()
        if key in TRADE_ALIASES:
            return TRADE_ALIASES[key]
        anomalies.append(AnomalyFlag("trade", "UNKNOWN_TRADE", raw_trade, "mapped unknown trade to general_labor"))
        return "general_labor"

    def normalize_certs(self, raw_certs: Any) -> tuple[str, ...]:
        if raw_certs is None:
            return ()
        if isinstance(raw_certs, str):
            parts = [p.strip() for p in raw_certs.replace(";", ",").split(",") if p.strip()]
        elif isinstance(raw_certs, (list, tuple, set)):
            parts = [str(item).strip() for item in raw_certs if str(item).strip()]
        else:
            parts = []
        resolved = []
        for token in parts:
            mapped = CERT_ALIASES.get(token.lower())
            if mapped and mapped not in resolved:
                resolved.append(mapped)
        return tuple(sorted(resolved))

    def normalize_shift(self, raw_shift: Any) -> str:
        if raw_shift is None or str(raw_shift).strip() == "":
            return "any"
        return SHIFT_ALIASES.get(str(raw_shift).strip().lower(), "any")

    def _parse_bounded_float(
        self,
        field_name: str,
        raw_value: Any,
        *,
        min_val: float,
        max_val: float,
        missing_fields: list[str],
        anomalies: list[AnomalyFlag],
        isolate_out_of_range: bool = True,
    ) -> float | None:
        if raw_value is None or raw_value == "":
            missing_fields.append(field_name)
            return None
        try:
            num = float(raw_value)
        except (TypeError, ValueError):
            anomalies.append(AnomalyFlag(field_name, "NON_NUMERIC", raw_value, "isolated non-numeric field"))
            missing_fields.append(field_name)
            return None
        if math.isnan(num) or math.isinf(num):
            anomalies.append(AnomalyFlag(field_name, "NON_FINITE", raw_value, "isolated NaN/Inf field"))
            missing_fields.append(field_name)
            return None
        if num < min_val or num > max_val:
            anomalies.append(
                AnomalyFlag(
                    field_name,
                    "OUT_OF_BOUNDS",
                    num,
                    f"value {num} outside [{min_val}, {max_val}]",
                )
            )
            if isolate_out_of_range:
                missing_fields.append(field_name)
                return None
        return num

    def _resolve_monthly_wage(
        self,
        payload: dict[str, Any],
        *,
        monthly_keys: tuple[str, ...],
        hourly_keys: tuple[str, ...],
        field_name: str,
        missing_fields: list[str],
        anomalies: list[AnomalyFlag],
    ) -> float | None:
        raw_monthly = None
        for key in monthly_keys:
            if key in payload and payload[key] is not None and payload[key] != "":
                raw_monthly = payload[key]
                break
        if raw_monthly is None:
            for hkey in hourly_keys:
                if hkey in payload and payload[hkey] is not None and payload[hkey] != "":
                    try:
                        hourly = float(payload[hkey])
                        if not (math.isnan(hourly) or math.isinf(hourly)):
                            raw_monthly = hourly * 208.0
                    except (TypeError, ValueError):
                        raw_monthly = payload[hkey]
                    break
        return self._parse_bounded_float(
            field_name,
            raw_monthly,
            min_val=self.min_monthly_wage,
            max_val=self.max_monthly_wage,
            missing_fields=missing_fields,
            anomalies=anomalies,
            isolate_out_of_range=True,
        )

    @staticmethod
    def _one_hot_trade(trade: str) -> tuple[float, ...]:
        return tuple(1.0 if item == trade else 0.0 for item in CANONICAL_TRADES)

    @staticmethod
    def _multi_hot_certs(certs: tuple[str, ...]) -> tuple[float, ...]:
        cert_set = set(certs)
        return tuple(1.0 if item in cert_set else 0.0 for item in CANONICAL_CERTS)

    def encode_worker(self, raw_frame: WorkerRawFrame) -> NormalizedWorkerProfile:
        p = raw_frame.payload
        missing: list[str] = []
        anomalies: list[AnomalyFlag] = []

        trade = self.normalize_trade(p.get("trade", p.get("job_type", p.get("skill_trade"))), anomalies)
        city = str(p.get("city", p.get("region_code", "unknown")) or "unknown").strip().lower()
        if city == "unknown":
            missing.append("city")

        certs = self.normalize_certs(p.get("certifications", p.get("certs", p.get("cert_tags"))))
        wage = self._resolve_monthly_wage(
            p,
            monthly_keys=("expected_monthly_wage", "salary_expect_cny", "expect_salary"),
            hourly_keys=("expected_hourly_wage", "hourly_wage"),
            field_name="expected_monthly_wage",
            missing_fields=missing,
            anomalies=anomalies,
        )
        years = self._parse_bounded_float(
            "years_experience",
            p.get("years_experience", p.get("work_years")),
            min_val=0.0,
            max_val=45.0,
            missing_fields=missing,
            anomalies=anomalies,
            isolate_out_of_range=True,
        )
        reliability = self._parse_bounded_float(
            "reliability_score",
            p.get("reliability_score", p.get("attendance_rate")),
            min_val=0.0,
            max_val=1.0,
            missing_fields=missing,
            anomalies=anomalies,
            isolate_out_of_range=True,
        )
        commute = self._parse_bounded_float(
            "max_commute_km",
            p.get("max_commute_km", p.get("commute_limit_km")),
            min_val=self.min_distance_km,
            max_val=self.max_distance_km,
            missing_fields=missing,
            anomalies=anomalies,
            isolate_out_of_range=False,
        )
        shift = self.normalize_shift(p.get("shift_preference", p.get("shift_pref")))
        registered_days = p.get("registered_days")
        is_cold = bool(p.get("is_cold_start", False)) or (
            registered_days is not None and isinstance(registered_days, (int, float)) and registered_days <= 7
        ) or len(missing) >= 2

        return NormalizedWorkerProfile(
            worker_id=raw_frame.worker_id,
            schema_version=raw_frame.schema_version,
            request_time=raw_frame.request_time,
            trade=trade,
            city=city,
            certifications=certs,
            expected_monthly_wage=wage,
            years_experience=years,
            reliability_score=reliability,
            shift_preference=shift,
            max_commute_km=commute,
            is_cold_start=is_cold,
            trade_vector=self._one_hot_trade(trade),
            cert_vector=self._multi_hot_certs(certs),
            missing_fields=tuple(sorted(set(missing))),
            anomalies=tuple(anomalies),
        )

    def encode_job(self, raw_frame: JobRawFrame) -> NormalizedJobProfile:
        p = raw_frame.payload
        missing: list[str] = []
        anomalies: list[AnomalyFlag] = []

        trade = self.normalize_trade(p.get("trade", p.get("required_trade", p.get("job_type"))), anomalies)
        city = str(p.get("city", p.get("region_code", "unknown")) or "unknown").strip().lower()
        if city == "unknown":
            missing.append("city")
        title = str(p.get("title", p.get("job_title", f"{trade}-position"))).strip()
        certs = self.normalize_certs(p.get("required_certs", p.get("cert_requirements")))
        wage = self._resolve_monthly_wage(
            p,
            monthly_keys=("offered_monthly_wage", "job_salary_cny", "monthly_pay"),
            hourly_keys=("offered_hourly_wage", "hourly_pay"),
            field_name="offered_monthly_wage",
            missing_fields=missing,
            anomalies=anomalies,
        )
        min_years = self._parse_bounded_float(
            "min_years_experience",
            p.get("min_years_experience", p.get("req_years")),
            min_val=0.0,
            max_val=30.0,
            missing_fields=missing,
            anomalies=anomalies,
            isolate_out_of_range=True,
        )
        distance = self._parse_bounded_float(
            "commute_distance_km",
            p.get("commute_distance_km", p.get("distance_km")),
            min_val=self.min_distance_km,
            max_val=500.0,
            missing_fields=missing,
            anomalies=anomalies,
            isolate_out_of_range=False,
        )
        shift = self.normalize_shift(p.get("shift_type", p.get("shift")))
        urgency = int(p.get("urgency_level", 3) or 3)
        urgency = max(1, min(5, urgency))
        is_cold_job = bool(p.get("is_cold_start_job", False)) or len(missing) >= 2

        return NormalizedJobProfile(
            job_id=raw_frame.job_id,
            schema_version=raw_frame.schema_version,
            title=title,
            trade=trade,
            city=city,
            required_certs=certs,
            offered_monthly_wage=wage,
            min_years_experience=min_years,
            shift_type=shift,
            commute_distance_km=distance,
            urgency_level=urgency,
            is_cold_start_job=is_cold_job,
            trade_vector=self._one_hot_trade(trade),
            cert_vector=self._multi_hot_certs(certs),
            missing_fields=tuple(sorted(set(missing))),
            anomalies=tuple(anomalies),
        )

    def build_pair(
        self,
        worker: NormalizedWorkerProfile,
        job: NormalizedJobProfile,
    ) -> PairFeatureFrame:
        if worker.trade == job.trade:
            trade_sim = 1.0
        else:
            key = (worker.trade, job.trade)
            rev = (job.trade, worker.trade)
            trade_sim = TRADE_AFFINITY.get(key, TRADE_AFFINITY.get(rev, 0.15))

        if not job.required_certs:
            cert_cov = 1.0
        else:
            worker_certs = set(worker.certifications)
            matched = sum(1 for cert in job.required_certs if cert in worker_certs)
            cert_cov = matched / len(job.required_certs)

        if worker.shift_preference == "any" or job.shift_type == "any":
            shift_match = 1.0
        elif worker.shift_preference == job.shift_type:
            shift_match = 1.0
        elif "rotational" in (worker.shift_preference, job.shift_type):
            shift_match = 0.65
        else:
            shift_match = 0.20

        city_match = 1.0 if (worker.city != "unknown" and worker.city == job.city) else 0.0

        wage_gap_ratio: float | None = None
        if worker.expected_monthly_wage is not None and job.offered_monthly_wage is not None:
            wage_gap_ratio = (job.offered_monthly_wage - worker.expected_monthly_wage) / max(
                worker.expected_monthly_wage, 1.0
            )

        raw_numeric: dict[str, float | None] = {
            "expected_monthly_wage": worker.expected_monthly_wage,
            "offered_monthly_wage": job.offered_monthly_wage,
            "years_experience": worker.years_experience,
            "min_years_experience": job.min_years_experience,
            "reliability_score": worker.reliability_score,
            "commute_distance_km": job.commute_distance_km,
            "wage_gap_ratio": wage_gap_ratio,
        }
        missing_count = sum(1 for val in raw_numeric.values() if val is None)
        missing_ratio = missing_count / len(raw_numeric)
        anomaly_count = len(worker.anomalies) + len(job.anomalies)

        return PairFeatureFrame(
            pair_id=f"{worker.worker_id}::{job.job_id}",
            worker=worker,
            job=job,
            trade_similarity=round(trade_sim, 4),
            cert_coverage=round(cert_cov, 4),
            shift_match=round(shift_match, 4),
            city_match=city_match,
            wage_gap_ratio=None if wage_gap_ratio is None else round(wage_gap_ratio, 4),
            missing_ratio=round(missing_ratio, 4),
            anomaly_count=anomaly_count,
            raw_numeric_features=raw_numeric,
        )
