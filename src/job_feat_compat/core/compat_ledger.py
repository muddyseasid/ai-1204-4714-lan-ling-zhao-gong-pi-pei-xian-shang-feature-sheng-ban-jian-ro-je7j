"""SQLite WAL state store for schema bridges, PIT history, feature cache, degrade switch, and audit receipts."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


class OptimisticLockError(RuntimeError):
    """Raised when a stale version attempts to overwrite a newer persisted state."""

    def __init__(self, entity_key: str, expected_version: int, actual_version: int) -> None:
        self.entity_key = entity_key
        self.expected_version = expected_version
        self.actual_version = actual_version
        super().__init__(
            f"Optimistic lock conflict on {entity_key}: expected version {expected_version}, "
            f"actual version {actual_version}"
        )


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def default_policy_path() -> Path:
    env_path = os.environ.get("JOB_FEAT_COMPAT_POLICY")
    if env_path:
        return Path(env_path)
    return Path(__file__).resolve().parents[3] / "configs" / "compat_policy.json"


def load_compat_policy(policy_path: str | Path | None = None) -> dict[str, Any]:
    target = Path(policy_path) if policy_path is not None else default_policy_path()
    with target.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def compute_config_digest(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


class CompatLedger:
    """Thread-safe SQLite WAL ledger shared across online feature compatibility modules."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self._is_memory = self.db_path == ":memory:"
        self._shared_conn: sqlite3.Connection | None = None
        if not self._is_memory:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        else:
            self._shared_conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._shared_conn.row_factory = sqlite3.Row
        self._init_schema()

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        if self._shared_conn is not None:
            conn = self._shared_conn
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            return

        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def close(self) -> None:
        if self._shared_conn is not None:
            self._shared_conn.close()
            self._shared_conn = None

    def _init_schema(self) -> None:
        with self.connection() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS schema_bridges (
                    bridge_id TEXT PRIMARY KEY,
                    source_version TEXT NOT NULL,
                    target_version TEXT NOT NULL,
                    effective_start TEXT NOT NULL,
                    effective_end TEXT NOT NULL,
                    field_mapping_json TEXT NOT NULL,
                    transform_rules_json TEXT NOT NULL,
                    config_digest TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'ACTIVE',
                    conflict_note TEXT NOT NULL DEFAULT '',
                    lock_version INTEGER NOT NULL DEFAULT 1,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS historical_hire_events (
                    event_id TEXT PRIMARY KEY,
                    worker_id TEXT NOT NULL,
                    job_id TEXT NOT NULL,
                    trade TEXT NOT NULL,
                    city TEXT NOT NULL,
                    applied_at TEXT NOT NULL,
                    hired_at TEXT,
                    outcome TEXT NOT NULL,
                    offered_monthly_wage REAL NOT NULL DEFAULT 0.0,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_hire_worker_time
                    ON historical_hire_events (worker_id, applied_at);

                CREATE TABLE IF NOT EXISTS feature_frame_cache (
                    cache_key TEXT PRIMARY KEY,
                    worker_id TEXT NOT NULL,
                    job_id TEXT NOT NULL,
                    bridge_version TEXT NOT NULL,
                    config_digest TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS degrade_switch_state (
                    scope_key TEXT PRIMARY KEY,
                    active_mode TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    missing_ratio REAL NOT NULL DEFAULT 0.0,
                    source_available INTEGER NOT NULL DEFAULT 1,
                    manual_override INTEGER NOT NULL DEFAULT 0,
                    lock_version INTEGER NOT NULL DEFAULT 1,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS parity_audit_receipts (
                    receipt_id TEXT PRIMARY KEY,
                    bridge_version TEXT NOT NULL,
                    config_digest TEXT NOT NULL,
                    degrade_mode TEXT NOT NULL,
                    pair_count INTEGER NOT NULL,
                    max_score_drift REAL NOT NULL,
                    empty_positive_state TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def upsert_schema_bridge(
        self,
        *,
        bridge_id: str,
        source_version: str,
        target_version: str,
        effective_start: str,
        effective_end: str,
        field_mapping: dict[str, str],
        transform_rules: dict[str, Any],
        status: str = "ACTIVE",
        conflict_note: str = "",
        expected_lock_version: int | None = None,
    ) -> dict[str, Any]:
        digest = compute_config_digest(
            {
                "bridge_id": bridge_id,
                "source_version": source_version,
                "target_version": target_version,
                "field_mapping": field_mapping,
                "transform_rules": transform_rules,
                "status": status,
            }
        )
        now = utc_now_iso()
        with self.connection() as conn:
            row = conn.execute(
                "SELECT lock_version FROM schema_bridges WHERE bridge_id = ?",
                (bridge_id,),
            ).fetchone()
            if row is None:
                if expected_lock_version is not None and expected_lock_version != 0:
                    raise OptimisticLockError(bridge_id, expected_lock_version, 0)
                new_version = 1
                conn.execute(
                    """
                    INSERT INTO schema_bridges (
                        bridge_id, source_version, target_version, effective_start, effective_end,
                        field_mapping_json, transform_rules_json, config_digest, status,
                        conflict_note, lock_version, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        bridge_id,
                        source_version,
                        target_version,
                        effective_start,
                        effective_end,
                        json.dumps(field_mapping, ensure_ascii=False, sort_keys=True),
                        json.dumps(transform_rules, ensure_ascii=False, sort_keys=True),
                        digest,
                        status,
                        conflict_note,
                        new_version,
                        now,
                    ),
                )
            else:
                current_version = int(row["lock_version"])
                if expected_lock_version is None or expected_lock_version != current_version:
                    raise OptimisticLockError(
                        bridge_id,
                        -1 if expected_lock_version is None else expected_lock_version,
                        current_version,
                    )
                new_version = current_version + 1
                cur = conn.execute(
                    """
                    UPDATE schema_bridges
                    SET source_version = ?, target_version = ?, effective_start = ?, effective_end = ?,
                        field_mapping_json = ?, transform_rules_json = ?, config_digest = ?,
                        status = ?, conflict_note = ?, lock_version = ?, updated_at = ?
                    WHERE bridge_id = ? AND lock_version = ?
                    """,
                    (
                        source_version,
                        target_version,
                        effective_start,
                        effective_end,
                        json.dumps(field_mapping, ensure_ascii=False, sort_keys=True),
                        json.dumps(transform_rules, ensure_ascii=False, sort_keys=True),
                        digest,
                        status,
                        conflict_note,
                        new_version,
                        now,
                        bridge_id,
                        current_version,
                    ),
                )
                if cur.rowcount != 1:
                    raise OptimisticLockError(bridge_id, expected_lock_version, current_version)
        return self.get_schema_bridge(bridge_id) or {}

    def get_schema_bridge(self, bridge_id: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM schema_bridges WHERE bridge_id = ?",
                (bridge_id,),
            ).fetchone()
        return self._decode_bridge_row(row) if row is not None else None

    def list_schema_bridges(self) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM schema_bridges ORDER BY effective_start ASC, bridge_id ASC"
            ).fetchall()
        return [self._decode_bridge_row(r) for r in rows]

    @staticmethod
    def _decode_bridge_row(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "bridge_id": row["bridge_id"],
            "source_version": row["source_version"],
            "target_version": row["target_version"],
            "effective_start": row["effective_start"],
            "effective_end": row["effective_end"],
            "field_mapping": json.loads(row["field_mapping_json"]),
            "transform_rules": json.loads(row["transform_rules_json"]),
            "config_digest": row["config_digest"],
            "status": row["status"],
            "conflict_note": row["conflict_note"],
            "lock_version": int(row["lock_version"]),
            "updated_at": row["updated_at"],
        }

    def record_hire_events(self, events: list[dict[str, Any]]) -> int:
        now = utc_now_iso()
        inserted = 0
        with self.connection() as conn:
            for item in events:
                conn.execute(
                    """
                    INSERT INTO historical_hire_events (
                        event_id, worker_id, job_id, trade, city, applied_at, hired_at,
                        outcome, offered_monthly_wage, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(event_id) DO UPDATE SET
                        hired_at = excluded.hired_at,
                        outcome = excluded.outcome,
                        offered_monthly_wage = excluded.offered_monthly_wage
                    """,
                    (
                        str(item["event_id"]),
                        str(item["worker_id"]),
                        str(item["job_id"]),
                        str(item.get("trade", "general_labor")),
                        str(item.get("city", "unknown")),
                        str(item["applied_at"]),
                        item.get("hired_at"),
                        str(item.get("outcome", "APPLIED")),
                        float(item.get("offered_monthly_wage", 0.0)),
                        now,
                    ),
                )
                inserted += 1
        return inserted

    def fetch_worker_events(self, worker_id: str) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT event_id, worker_id, job_id, trade, city, applied_at, hired_at,
                       outcome, offered_monthly_wage
                FROM historical_hire_events
                WHERE worker_id = ?
                ORDER BY applied_at ASC, event_id ASC
                """,
                (worker_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def put_cached_frame(
        self,
        *,
        cache_key: str,
        worker_id: str,
        job_id: str,
        bridge_version: str,
        config_digest: str,
        payload: dict[str, Any],
    ) -> None:
        now = utc_now_iso()
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO feature_frame_cache (
                    cache_key, worker_id, job_id, bridge_version, config_digest, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    bridge_version = excluded.bridge_version,
                    config_digest = excluded.config_digest,
                    payload_json = excluded.payload_json,
                    created_at = excluded.created_at
                """,
                (
                    cache_key,
                    worker_id,
                    job_id,
                    bridge_version,
                    config_digest,
                    json.dumps(payload, ensure_ascii=False, sort_keys=True),
                    now,
                ),
            )

    def get_cached_frame(self, cache_key: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM feature_frame_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
        if row is None:
            return None
        return {
            "cache_key": row["cache_key"],
            "worker_id": row["worker_id"],
            "job_id": row["job_id"],
            "bridge_version": row["bridge_version"],
            "config_digest": row["config_digest"],
            "payload": json.loads(row["payload_json"]),
            "created_at": row["created_at"],
        }

    def purge_stale_cache(self, active_bridge_version: str, active_config_digest: str) -> int:
        with self.connection() as conn:
            cur = conn.execute(
                """
                DELETE FROM feature_frame_cache
                WHERE bridge_version != ? OR config_digest != ?
                """,
                (active_bridge_version, active_config_digest),
            )
            return int(cur.rowcount)

    def get_degrade_state(self, scope_key: str = "global") -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM degrade_switch_state WHERE scope_key = ?",
                (scope_key,),
            ).fetchone()
        if row is None:
            return None
        return {
            "scope_key": row["scope_key"],
            "active_mode": row["active_mode"],
            "reason": row["reason"],
            "missing_ratio": float(row["missing_ratio"]),
            "source_available": bool(row["source_available"]),
            "manual_override": bool(row["manual_override"]),
            "lock_version": int(row["lock_version"]),
            "updated_at": row["updated_at"],
        }

    def save_degrade_state(
        self,
        *,
        scope_key: str,
        active_mode: str,
        reason: str,
        missing_ratio: float,
        source_available: bool,
        manual_override: bool,
        expected_lock_version: int | None = None,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self.connection() as conn:
            row = conn.execute(
                "SELECT lock_version FROM degrade_switch_state WHERE scope_key = ?",
                (scope_key,),
            ).fetchone()
            if row is None:
                if expected_lock_version is not None and expected_lock_version != 0:
                    raise OptimisticLockError(f"degrade:{scope_key}", expected_lock_version, 0)
                conn.execute(
                    """
                    INSERT INTO degrade_switch_state (
                        scope_key, active_mode, reason, missing_ratio,
                        source_available, manual_override, lock_version, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                    """,
                    (
                        scope_key,
                        active_mode,
                        reason,
                        float(missing_ratio),
                        1 if source_available else 0,
                        1 if manual_override else 0,
                        now,
                    ),
                )
            else:
                current_version = int(row["lock_version"])
                if expected_lock_version is not None and expected_lock_version != current_version:
                    raise OptimisticLockError(
                        f"degrade:{scope_key}",
                        expected_lock_version,
                        current_version,
                    )
                new_version = current_version + 1
                cur = conn.execute(
                    """
                    UPDATE degrade_switch_state
                    SET active_mode = ?, reason = ?, missing_ratio = ?, source_available = ?,
                        manual_override = ?, lock_version = ?, updated_at = ?
                    WHERE scope_key = ? AND lock_version = ?
                    """,
                    (
                        active_mode,
                        reason,
                        float(missing_ratio),
                        1 if source_available else 0,
                        1 if manual_override else 0,
                        new_version,
                        now,
                        scope_key,
                        current_version,
                    ),
                )
                if cur.rowcount != 1:
                    raise OptimisticLockError(
                        f"degrade:{scope_key}",
                        expected_lock_version or current_version,
                        current_version,
                    )
        return self.get_degrade_state(scope_key) or {}

    def save_parity_receipt(
        self,
        *,
        receipt_id: str,
        bridge_version: str,
        config_digest: str,
        degrade_mode: str,
        pair_count: int,
        max_score_drift: float,
        empty_positive_state: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO parity_audit_receipts (
                    receipt_id, bridge_version, config_digest, degrade_mode, pair_count,
                    max_score_drift, empty_positive_state, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(receipt_id) DO UPDATE SET
                    bridge_version = excluded.bridge_version,
                    config_digest = excluded.config_digest,
                    degrade_mode = excluded.degrade_mode,
                    pair_count = excluded.pair_count,
                    max_score_drift = excluded.max_score_drift,
                    empty_positive_state = excluded.empty_positive_state,
                    payload_json = excluded.payload_json,
                    created_at = excluded.created_at
                """,
                (
                    receipt_id,
                    bridge_version,
                    config_digest,
                    degrade_mode,
                    int(pair_count),
                    float(max_score_drift),
                    empty_positive_state,
                    json.dumps(payload, ensure_ascii=False, sort_keys=True),
                    now,
                ),
            )
        return self.get_parity_receipt(receipt_id) or {}

    def get_parity_receipt(self, receipt_id: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM parity_audit_receipts WHERE receipt_id = ?",
                (receipt_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "receipt_id": row["receipt_id"],
            "bridge_version": row["bridge_version"],
            "config_digest": row["config_digest"],
            "degrade_mode": row["degrade_mode"],
            "pair_count": int(row["pair_count"]),
            "max_score_drift": float(row["max_score_drift"]),
            "empty_positive_state": row["empty_positive_state"],
            "payload": json.loads(row["payload_json"]),
            "created_at": row["created_at"],
        }

    def list_parity_receipts(self, limit: int = 20) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM parity_audit_receipts ORDER BY created_at DESC, receipt_id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [
            {
                "receipt_id": r["receipt_id"],
                "bridge_version": r["bridge_version"],
                "config_digest": r["config_digest"],
                "degrade_mode": r["degrade_mode"],
                "pair_count": int(r["pair_count"]),
                "max_score_drift": float(r["max_score_drift"]),
                "empty_positive_state": r["empty_positive_state"],
                "payload": json.loads(r["payload_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]
