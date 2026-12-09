from __future__ import annotations

import json
import os
import signal
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from fitness_plan_feats import FitnessFeatureOrchestrator
from fitness_plan_feats.core import (
    OptimisticCasError,
    PulseVaultError,
    StaleViewVersionError,
    ViewIntervalOverlapError,
)

ENDPOINTS: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "desc": "Vault health check and active view hash"},
    {"method": "GET", "path": "/routes", "desc": "API route catalog"},
    {"method": "GET", "path": "/api/pulse/views", "desc": "Active and historical wearable profile views"},
    {"method": "POST", "path": "/api/pulse/views/activate", "desc": "Upgrade or activate profile view with CAS lock"},
    {"method": "POST", "path": "/api/pulse/features/compile", "desc": "Compile course-plan input packet for member"},
    {"method": "POST", "path": "/api/pulse/features/batch", "desc": "Compile a pinned, idempotent multi-member batch"},
    {"method": "POST", "path": "/api/pulse/features/batch-check", "desc": "Check batch=1 vs padded batch=8 invariance"},
    {"method": "GET", "path": "/api/pulse/batch", "desc": "Inspect pending/delivered/superseded packets of a batch request"},
    {"method": "POST", "path": "/api/pulse/batch/deliver", "desc": "Confirm delivery of still-valid pending packets"},
    {"method": "POST", "path": "/api/pulse/batch/recheck", "desc": "Re-evaluate a batch after view rollback"},
    {"method": "GET", "path": "/api/pulse/audits", "desc": "Retrieve SQLite WAL pulse audit entries and stats"},
    {"method": "GET", "path": "/api/pulse/drift-report", "desc": "Inspect dropout repair summary and OOD counters"},
)


class PulseApiRouter:
    """Method-and-path dispatcher decoupled from HTTP transport plumbing."""

    def __init__(self, orchestrator: FitnessFeatureOrchestrator) -> None:
        self.orch = orchestrator

    def dispatch(self, method: str, raw_target: str, body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
        parsed = urlparse(raw_target)
        path = parsed.path
        qs = parse_qs(parsed.query)
        data = body or {}

        if method == "GET" and path == "/healthz":
            prof = self.orch.vault_svc.active_profile()
            return HTTPStatus.OK, {
                "healthy": True,
                "service": "fitness_plan_feats",
                "active_view": prof.view_name,
                "view_config_hash": prof.view_config_hash,
            }
        if method == "GET" and path == "/routes":
            return HTTPStatus.OK, {"routes": list(ENDPOINTS)}
        if method == "GET" and path == "/api/pulse/views":
            return HTTPStatus.OK, {
                "active": self.orch.vault_svc.active_profile().serialize(),
                "views": [v.serialize() for v in self.orch.vault_svc.all_views()],
            }
        if method == "GET" and path == "/api/pulse/audits":
            lim = int((qs.get("limit") or ["50"])[0])
            return HTTPStatus.OK, {
                "stats": self.orch.audits.compute_stats(limit=lim).as_dict(),
                "audits": [a.as_dict() for a in self.orch.audits.recent_audits(limit=lim)],
            }
        if method == "GET" and path == "/api/pulse/drift-report":
            stats = self.orch.audits.compute_stats().as_dict()
            return HTTPStatus.OK, {
                "dropout_summary": self.orch.imputer.dropout_health_summary(),
                "ood_count": stats["ood_count"],
                "rookie_fallback_count": stats["rookie_fallback_count"],
                "cache_generation": self.orch.compiler.cache_generation,
            }
        if method == "POST" and path == "/api/pulse/views/activate":
            spec = data.get("view_spec", data)
            expected_cas = data.get("expected_cas_token")
            activate = bool(data.get("activate", True))
            return HTTPStatus.OK, self.orch.activate_profile_view(spec, expected_cas_token=expected_cas, activate=activate)
        if method == "POST" and path == "/api/pulse/features/compile":
            width = int(data.get("batch_width", 1))
            return HTTPStatus.OK, self.orch.compile_member_features(
                data,
                batch_width=width,
                idempotency_key=data.get("idempotency_key"),
            )
        if method == "POST" and path == "/api/pulse/features/batch":
            members = data.get("members")
            if not isinstance(members, list):
                raise ValueError("Field 'members' must be a list of member slot payloads")
            report = self.orch.compile_member_batch(
                members,
                request_id=data.get("request_id"),
                batch_width=data.get("batch_width"),
                view_name=data.get("view_name"),
                view_config_hash=data.get("view_config_hash"),
            )
            return HTTPStatus.OK, report.as_dict()
        if method == "GET" and path == "/api/pulse/batch":
            request_id = (qs.get("request_id") or [""])[0]
            if not request_id:
                raise ValueError("Query parameter 'request_id' is required")
            packets = self.orch.gateway.get_request_packets(request_id)
            return HTTPStatus.OK, {
                "request_id": request_id,
                "packets": [p.as_dict() for p in packets],
            }
        if method == "POST" and path == "/api/pulse/batch/deliver":
            request_id = str(data.get("request_id") or "")
            if not request_id:
                raise ValueError("Field 'request_id' is required")
            return HTTPStatus.OK, self.orch.confirm_batch_delivery(
                request_id,
                member_id=data.get("member_id"),
            )
        if method == "POST" and path == "/api/pulse/batch/recheck":
            request_id = str(data.get("request_id") or "")
            if not request_id:
                raise ValueError("Field 'request_id' is required")
            return HTTPStatus.OK, self.orch.recheck_batch(request_id)
        if method == "POST" and path == "/api/pulse/features/batch-check":
            return HTTPStatus.OK, self.orch.check_batch_parity(data)
        return HTTPStatus.NOT_FOUND, {"error": "ROUTE_NOT_FOUND", "path": path}


class PulseHttpHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    router: PulseApiRouter

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _reply(self, status: int, obj: dict[str, Any]) -> None:
        blob = json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(blob)))
        self.end_headers()
        self.wfile.write(blob)

    def do_GET(self) -> None:  # noqa: N802
        try:
            code, payload = self.router.dispatch("GET", self.path)
            self._reply(code, payload)
        except StaleViewVersionError as err:
            self._reply(HTTPStatus.CONFLICT, {"error": type(err).__name__, "detail": str(err)})
        except PulseVaultError as err:
            self._reply(HTTPStatus.BAD_REQUEST, {"error": type(err).__name__, "detail": str(err)})

    def do_POST(self) -> None:  # noqa: N802
        try:
            n_bytes = int(self.headers.get("Content-Length", "0") or "0")
            body = json.loads(self.rfile.read(n_bytes).decode("utf-8")) if n_bytes > 0 else {}
            if not isinstance(body, dict):
                raise ValueError("Payload must be a JSON object")
            code, payload = self.router.dispatch("POST", self.path, body)
            self._reply(code, payload)
        except (OptimisticCasError, ViewIntervalOverlapError, StaleViewVersionError) as err:
            self._reply(HTTPStatus.CONFLICT, {"error": type(err).__name__, "detail": str(err)})
        except (PulseVaultError, ValueError, KeyError, json.JSONDecodeError) as err:
            self._reply(HTTPStatus.BAD_REQUEST, {"error": type(err).__name__, "detail": str(err)})


def start_pulse_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    vault_db: str | None = None,
) -> tuple[ThreadingHTTPServer, FitnessFeatureOrchestrator]:
    db_file = vault_db or os.environ.get("FITNESS_VAULT_DB") or "/tmp/pulse_vault.db"
    orch = FitnessFeatureOrchestrator(db_file)
    router = PulseApiRouter(orch)

    class BoundHandler(PulseHttpHandler):
        pass

    BoundHandler.router = router
    httpd = ThreadingHTTPServer((host, port), BoundHandler)
    return httpd, orch


def run_forever() -> int:
    host = os.environ.get("FITNESS_HTTP_HOST", "0.0.0.0")
    port = int(os.environ.get("FITNESS_HTTP_PORT", "8000"))
    httpd, _ = start_pulse_server(host=host, port=port)

    def _stop(_sig: int, _frm: Any) -> None:
        httpd.shutdown()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    try:
        httpd.serve_forever()
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(run_forever())
