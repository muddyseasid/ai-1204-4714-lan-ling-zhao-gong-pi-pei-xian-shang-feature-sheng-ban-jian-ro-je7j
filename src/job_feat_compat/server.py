"""Pure-stdlib ThreadingHTTPServer exposing online feature compatibility and fallback APIs."""

from __future__ import annotations

import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from job_feat_compat.cli import CompatRuntime, load_json_file, project_root_dir
from job_feat_compat.core.compat_ledger import OptimisticLockError


ROUTE_CATALOG: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Service liveness and SQLite ledger status"},
    {"method": "GET", "path": "/routes", "summary": "List available API routes"},
    {"method": "GET", "path": "/api/bridges", "summary": "List registered feature schema bridges"},
    {"method": "POST", "path": "/api/bridges/upgrade", "summary": "Register or upgrade a schema bridge with optimistic lock"},
    {"method": "GET", "path": "/api/degrade", "summary": "Inspect persisted degrade switch state"},
    {"method": "POST", "path": "/api/degrade/toggle", "summary": "Toggle degrade switch mode with optimistic lock"},
    {"method": "POST", "path": "/api/match", "summary": "Score candidate pairs and return routed recommendation sheet"},
    {"method": "POST", "path": "/api/parity", "summary": "Execute dual-version feature alignment parity audit"},
    {"method": "GET", "path": "/api/parity/receipts", "summary": "List persisted parity audit receipts"},
)


def _parse_json_body(body_bytes: bytes) -> dict[str, Any]:
    if not body_bytes:
        return {}
    decoded = body_bytes.decode("utf-8")
    parsed = json.loads(decoded)
    if not isinstance(parsed, dict):
        raise ValueError("Request body must be a JSON object")
    return parsed


def dispatch_request(
    method: str,
    raw_path: str,
    body_bytes: bytes = b"",
    *,
    runtime: CompatRuntime,
) -> tuple[int, dict[str, Any]]:
    """Pure HTTP request dispatcher shared by ThreadingHTTPServer and deterministic tests."""
    parsed_url = urlparse(raw_path)
    path = parsed_url.path.rstrip("/") or "/"
    query = parse_qs(parsed_url.query)
    verb = method.upper()

    try:
        if verb == "GET" and path == "/healthz":
            state = runtime.degrade_switch.get_state("global")
            bridges = runtime.version_bridge.list_bridges()
            return HTTPStatus.OK, {
                "status": "ok",
                "service": "job_feat_compat",
                "active_degrade_mode": state.active_mode,
                "bridge_count": len(bridges),
            }

        if verb == "GET" and path == "/routes":
            return HTTPStatus.OK, {"routes": list(ROUTE_CATALOG)}

        if verb == "GET" and path == "/api/bridges":
            bridges = [item.to_dict() for item in runtime.version_bridge.list_bridges()]
            return HTTPStatus.OK, {"bridges": bridges}

        if verb == "POST" and path == "/api/bridges/upgrade":
            body = _parse_json_body(body_bytes)
            outcome = runtime.version_bridge.register_or_upgrade_bridge(
                bridge_id=str(body["bridge_id"]),
                source_version=str(body.get("source_version", "v1.0")),
                target_version=str(body.get("target_version", "v2.0")),
                effective_start=str(body["effective_start"]),
                effective_end=str(body["effective_end"]),
                field_mapping=dict(body["field_mapping"]),
                transform_rules=dict(body.get("transform_rules", {})),
                expected_lock_version=body.get("expected_lock_version"),
                desired_status=str(body.get("status", "ACTIVE")),
            )
            status = HTTPStatus.CONFLICT if outcome.has_conflict else HTTPStatus.OK
            return int(status), outcome.to_dict()

        if verb == "GET" and path == "/api/degrade":
            scope = query.get("scope", ["global"])[0]
            state = runtime.degrade_switch.get_state(scope)
            return HTTPStatus.OK, state.to_dict()

        if verb == "POST" and path == "/api/degrade/toggle":
            body = _parse_json_body(body_bytes)
            state = runtime.degrade_switch.toggle_switch(
                target_mode=str(body["target_mode"]),
                reason=str(body.get("reason", "api_manual_toggle")),
                expected_lock_version=int(body["expected_lock_version"]),
                scope_key=str(body.get("scope_key", "global")),
                manual_override=bool(body.get("manual_override", True)),
                source_available=bool(body.get("source_available", True)),
                missing_ratio=float(body.get("missing_ratio", 0.0)),
            )
            return HTTPStatus.OK, state.to_dict()

        if verb == "POST" and path == "/api/match":
            body = _parse_json_body(body_bytes)
            dataset = body.get("dataset")
            if dataset is None:
                sample_file = project_root_dir() / "sample_data" / "baseline_v1_v2_frames.json"
                dataset = load_json_file(sample_file)
            result = runtime.run_dual_version_pipeline(
                dataset,
                source_available=bool(body.get("source_available", True)),
                scope_key=str(body.get("scope_key", "global")),
                use_cache=bool(body.get("use_cache", True)),
            )
            return HTTPStatus.OK, result

        if verb == "POST" and path == "/api/parity":
            body = _parse_json_body(body_bytes)
            dataset = body.get("dataset")
            if dataset is None:
                sample_file = project_root_dir() / "sample_data" / "baseline_v1_v2_frames.json"
                dataset = load_json_file(sample_file)
            result = runtime.run_dual_version_pipeline(
                dataset,
                source_available=bool(body.get("source_available", True)),
                scope_key=str(body.get("scope_key", "global")),
                receipt_id=body.get("receipt_id"),
                use_cache=bool(body.get("use_cache", True)),
            )
            return HTTPStatus.OK, result["parity_receipt"]

        if verb == "GET" and path == "/api/parity/receipts":
            limit = int(query.get("limit", ["20"])[0])
            receipts = runtime.parity_report.list_receipts(limit=limit)
            return HTTPStatus.OK, {"receipts": receipts}

        return HTTPStatus.NOT_FOUND, {"error": "NotFound", "path": path}

    except OptimisticLockError as exc:
        return HTTPStatus.CONFLICT, {
            "error": "OptimisticLockError",
            "entity_key": exc.entity_key,
            "expected_version": exc.expected_version,
            "actual_version": exc.actual_version,
            "detail": str(exc),
        }
    except (KeyError, ValueError, json.JSONDecodeError) as exc:
        return HTTPStatus.BAD_REQUEST, {"error": type(exc).__name__, "detail": str(exc)}
    except LookupError as exc:
        return HTTPStatus.NOT_FOUND, {"error": "LookupError", "detail": str(exc)}


def create_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    *,
    db_path: str | None = None,
    policy_path: str | None = None,
) -> ThreadingHTTPServer:
    resolved_db = db_path or os.environ.get("JOB_FEAT_COMPAT_DB", "runtime/compat_ledger.sqlite3")
    resolved_policy = policy_path or os.environ.get("JOB_FEAT_COMPAT_POLICY")
    runtime = CompatRuntime(db_path=resolved_db, policy_path=resolved_policy)
    runtime.bootstrap_defaults()

    class CompatRequestHandler(BaseHTTPRequestHandler):
        def _handle(self, method: str) -> None:
            content_len = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(content_len) if content_len > 0 else b""
            status, payload = dispatch_request(method, self.path, body, runtime=runtime)
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            self._handle("GET")

        def do_POST(self) -> None:
            self._handle("POST")

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer((host, port), CompatRequestHandler)
    server.runtime = runtime  # type: ignore[attr-defined]
    return server


def main() -> None:
    host = os.environ.get("JOB_FEAT_COMPAT_HOST", "0.0.0.0")
    port = int(os.environ.get("JOB_FEAT_COMPAT_PORT", "8000"))
    server = create_server(host=host, port=port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        server.runtime.ledger.close()  # type: ignore[attr-defined]


if __name__ == "__main__":
    main()
