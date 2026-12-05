"""CLI orchestrator for blue-collar recruitment feature compatibility and cold-start fallback."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from job_feat_compat.core.compat_ledger import (
    CompatLedger,
    OptimisticLockError,
    load_compat_policy,
)
from job_feat_compat.degrade_switch.service import DegradeSwitchService
from job_feat_compat.leakage_shield.service import LeakageShieldService
from job_feat_compat.match_predictor.service import MatchPredictorService
from job_feat_compat.missing_imputer.service import MissingImputerService
from job_feat_compat.parity_report.service import ParityReportService
from job_feat_compat.version_bridge.service import VersionBridgeService
from job_feat_compat.worker_profile.service import WorkerProfileService


def project_root_dir() -> Path:
    return Path(__file__).resolve().parents[2]


def load_json_file(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


class CompatRuntime:
    """Wires all 7 independent business services over a shared SQLite WAL ledger."""

    def __init__(
        self,
        *,
        db_path: str | Path = ":memory:",
        policy_path: str | Path | None = None,
    ) -> None:
        self.policy = load_compat_policy(policy_path)
        self.ledger = CompatLedger(db_path=db_path)
        self.worker_profile = WorkerProfileService(policy=self.policy)
        self.version_bridge = VersionBridgeService(ledger=self.ledger)
        self.leakage_shield = LeakageShieldService(ledger=self.ledger)
        self.missing_imputer = MissingImputerService(
            ledger=self.ledger,
            policy=self.policy,
            version_bridge=self.version_bridge,
        )
        self.match_predictor = MatchPredictorService(policy=self.policy)
        self.degrade_switch = DegradeSwitchService(ledger=self.ledger, policy=self.policy)
        self.parity_report = ParityReportService(ledger=self.ledger, policy=self.policy)

    def bootstrap_defaults(self, sample_dir: Path | None = None) -> None:
        self.version_bridge.seed_default_v1_v2_bridge()
        self.degrade_switch.get_state("global")
        base_dir = sample_dir or (project_root_dir() / "sample_data")
        hire_file = base_dir / "historical_hire_ledger.json"
        if hire_file.is_file():
            hire_data = load_json_file(hire_file)
            self.leakage_shield.ingest_hire_events(hire_data.get("events", []))

    def run_dual_version_pipeline(
        self,
        dataset: dict[str, Any],
        *,
        source_available: bool = True,
        scope_key: str = "global",
        receipt_id: str | None = None,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        request_time = str(dataset.get("request_time", "2026-10-15T10:00:00Z"))
        pairs_raw = dataset.get("pairs", [])
        bridge_ver, bridge_digest = self.version_bridge.active_version_stamp(at_time=request_time)

        v1_frames = []
        v2_frames = []
        labels_by_pair: dict[str, int] = {}

        for item in pairs_raw:
            bridged_w = self.version_bridge.bridge_v1_to_v2(
                item["v1_worker"],
                at_time=request_time,
            )
            bridged_j = self.version_bridge.bridge_v1_to_v2(
                item["v1_job"],
                at_time=request_time,
            )
            v1_frame = self.worker_profile.build_pair_frame(
                bridged_w.mapped_payload,
                bridged_j.mapped_payload,
                schema_version=bridged_w.target_version,
                request_time=request_time,
            )
            v2_frame = self.worker_profile.build_pair_frame(
                item["v2_worker"],
                item["v2_job"],
                schema_version="v2.0",
                request_time=request_time,
            )
            v1_frames.append(v1_frame)
            v2_frames.append(v2_frame)
            if "label" in item:
                labels_by_pair[v2_frame.pair_id] = int(item["label"])

        pit_snapshots = self.leakage_shield.extract_batch_pit_features(
            [frame.worker for frame in v2_frames]
        )

        if self.missing_imputer.current_summary() is None:
            self.missing_imputer.fit_cohort_stats(v2_frames, pit_snapshots)

        v1_vectors = self.missing_imputer.transform_batch(
            v1_frames,
            pit_snapshots,
            bridge_version=bridge_ver,
            bridge_config_digest=bridge_digest,
            use_cache=False,
        )
        v2_vectors = self.missing_imputer.transform_batch(
            v2_frames,
            pit_snapshots,
            bridge_version=bridge_ver,
            bridge_config_digest=bridge_digest,
            use_cache=use_cache,
        )

        v1_preds = self.match_predictor.score_batch(v1_vectors)
        v2_preds = self.match_predictor.score_batch(v2_vectors)
        invariance = self.match_predictor.verify_batch_invariance(v2_vectors)

        routed_sheet = self.degrade_switch.evaluate_and_route(
            frames=v2_frames,
            vectors=v2_vectors,
            predictions=v2_preds,
            source_available=source_available,
            scope_key=scope_key,
        )
        receipt = self.parity_report.build_and_persist_receipt(
            v1_vectors=v1_vectors,
            v2_vectors=v2_vectors,
            v1_predictions=v1_preds,
            v2_predictions=v2_preds,
            routed_sheet=routed_sheet,
            labels_by_pair=labels_by_pair,
            receipt_id=receipt_id,
        )
        return {
            "request_time": request_time,
            "bridge_version": bridge_ver,
            "config_digest": self.missing_imputer.combined_config_digest(bridge_digest),
            "frame_health": self.worker_profile.summarize_frame_health(v2_frames),
            "batch_invariance": invariance.to_dict(),
            "routed_sheet": routed_sheet.to_dict(),
            "parity_receipt": receipt.to_dict(),
            "cache_traces": [
                vec.cache_trace.to_dict() for vec in v2_vectors if vec.cache_trace is not None
            ],
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="job-feat-compat",
        description="Blue-collar recruitment online feature upgrade compatibility and cold-start fallback CLI",
    )
    parser.add_argument(
        "--db",
        default=os.environ.get("JOB_FEAT_COMPAT_DB", ":memory:"),
        help="SQLite ledger path (defaults to :memory: or JOB_FEAT_COMPAT_DB)",
    )
    parser.add_argument(
        "--policy",
        default=os.environ.get("JOB_FEAT_COMPAT_POLICY"),
        help="Path to compat_policy.json",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run baseline v1/v2 dual-version alignment and recommendation demo")
    sub.add_parser("degraded", help="Run cold-start dirty/OOD degraded fallback and empty-positive audit")

    up_p = sub.add_parser("upgrade-bridge", help="Register or upgrade a v1<->v2 feature bridge with locking")
    up_p.add_argument("--bridge-id", default="bridge-v1-v2-primary")
    up_p.add_argument("--source-version", default="v1.0")
    up_p.add_argument("--target-version", default="v2.0")
    up_p.add_argument("--effective-start", default="2026-01-01T00:00:00Z")
    up_p.add_argument("--effective-end", default="2027-01-01T00:00:00Z")
    up_p.add_argument("--wage-factor", type=float, default=1.05)
    up_p.add_argument("--expected-lock", type=int, default=1)

    match_p = sub.add_parser("match", help="Score candidate pairs and emit routed recommendation sheet")
    match_p.add_argument("--input", default="", help="Optional JSON dataset path")
    match_p.add_argument("--source-offline", action="store_true", help="Simulate online feature source outage")

    deg_p = sub.add_parser("toggle-degrade", help="Toggle persisted degrade switch mode with optimistic lock")
    deg_p.add_argument("--mode", required=True, choices=["FULL_MODEL", "SKILL_RULE_FALLBACK", "REGIONAL_URGENT_FLOOR"])
    deg_p.add_argument("--expected-lock", type=int, required=True)
    deg_p.add_argument("--reason", default="operator_cli_toggle")
    deg_p.add_argument("--scope", default="global")

    par_p = sub.add_parser("parity", help="Run dual-version parity audit or list persisted receipts")
    par_p.add_argument("--input", default="", help="Optional JSON dataset path")
    par_p.add_argument("--list", action="store_true", help="List persisted audit receipts")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    runtime = CompatRuntime(db_path=args.db, policy_path=args.policy)
    sample_dir = project_root_dir() / "sample_data"
    runtime.bootstrap_defaults(sample_dir)

    try:
        if args.command == "demo":
            baseline = load_json_file(sample_dir / "baseline_v1_v2_frames.json")
            output = runtime.run_dual_version_pipeline(baseline, scope_key="demo")
        elif args.command == "degraded":
            baseline = load_json_file(sample_dir / "baseline_v1_v2_frames.json")
            runtime.run_dual_version_pipeline(baseline, scope_key="baseline-warm")
            dirty = load_json_file(sample_dir / "dirty_degraded_frames.json")
            output = runtime.run_dual_version_pipeline(dirty, scope_key="degraded")
        elif args.command == "upgrade-bridge":
            pack = load_json_file(sample_dir / "schema_upgrade_pack.json")
            patch = dict(pack["upgrade_v21_patch"])
            rules = dict(patch["transform_rules"])
            rules["expected_monthly_wage"] = {
                **rules.get("expected_monthly_wage", {}),
                "factor": args.wage_factor,
            }
            outcome = runtime.version_bridge.register_or_upgrade_bridge(
                bridge_id=args.bridge_id,
                source_version=args.source_version,
                target_version=args.target_version,
                effective_start=args.effective_start,
                effective_end=args.effective_end,
                field_mapping=patch["field_mapping"],
                transform_rules=rules,
                expected_lock_version=args.expected_lock,
            )
            output = outcome.to_dict()
        elif args.command == "match":
            dataset_path = Path(args.input) if args.input else (sample_dir / "baseline_v1_v2_frames.json")
            dataset = load_json_file(dataset_path)
            output = runtime.run_dual_version_pipeline(
                dataset,
                source_available=not args.source_offline,
                scope_key="match",
            )
        elif args.command == "toggle-degrade":
            state = runtime.degrade_switch.toggle_switch(
                target_mode=args.mode,
                reason=args.reason,
                expected_lock_version=args.expected_lock,
                scope_key=args.scope,
                manual_override=True,
            )
            output = state.to_dict()
        elif args.command == "parity":
            if args.list:
                output = {"receipts": runtime.parity_report.list_receipts()}
            else:
                dataset_path = Path(args.input) if args.input else (sample_dir / "baseline_v1_v2_frames.json")
                dataset = load_json_file(dataset_path)
                result = runtime.run_dual_version_pipeline(dataset, scope_key="parity")
                output = result["parity_receipt"]
        else:
            parser.error(f"Unknown command: {args.command}")
            return 2
    except (OptimisticLockError, ValueError, LookupError) as exc:
        print(json.dumps({"error": type(exc).__name__, "detail": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    finally:
        runtime.ledger.close()

    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
