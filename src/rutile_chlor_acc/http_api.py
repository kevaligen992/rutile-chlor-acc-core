"""Stdlib ThreadingHTTPServer API for rutile chlorinator gradient alignment and checkpoints."""

from __future__ import annotations

import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from .pipeline import ChlorinatorPipeline, PipelineConfig
from .titania_repo.contracts import IdempotencyConflict, OptimisticLockConflict

ROUTES_MANIFEST: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and SQLite WAL journal status"},
    {"method": "GET", "path": "/routes", "summary": "Available chlorinator HTTP API routes"},
    {"method": "POST", "path": "/chlorinator/charges/align", "summary": "Batch-invariant alignment and checkpoint commit"},
    {"method": "GET", "path": "/chlorinator/checkpoints", "summary": "List persisted TiCl4 conversion checkpoints"},
    {"method": "POST", "path": "/chlorinator/shards/retract", "summary": "Retract a furnace shard and replay remaining shards"},
    {"method": "POST", "path": "/chlorinator/rules", "summary": "Update sparger blockage and natural-rutile safety rules"},
    {"method": "GET", "path": "/chlorinator/shards", "summary": "Inspect shard ledger with frozen historical adjudications"},
    {"method": "POST", "path": "/chlorinator/reconcile", "summary": "Read-only current-rule re-adjudication of historical shards"},
)


class ChlorinatorHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer holding a shared ChlorinatorPipeline and write lock."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], pipeline: ChlorinatorPipeline) -> None:
        self.pipeline = pipeline
        self.api_lock = threading.Lock()
        super().__init__(server_address, ChlorinatorRequestHandler)


class ChlorinatorRequestHandler(BaseHTTPRequestHandler):
    """JSON request handler for fluidized-bed chlorinator control routes."""

    server: ChlorinatorHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(int(status))
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        data = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON request body must be an object")
        return data

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path, query = parsed.path.rstrip("/") or "/", parse_qs(parsed.query)
        if path == "/healthz":
            self._send_json(HTTPStatus.OK, {
                "status": "ok",
                "service": "rutile_chlor_acc",
                "recipe_version": self.server.pipeline.schema.recipe_version,
                "rule_revision": self.server.pipeline.safety_rule.rule_revision,
                "journal_mode": self.server.pipeline.repository.journal_mode(),
            })
            return
        if path == "/routes":
            self._send_json(HTTPStatus.OK, {"routes": list(ROUTES_MANIFEST)})
            return
        if path == "/chlorinator/checkpoints":
            version = query.get("recipe_version", [None])[0]
            try:
                limit = max(1, min(500, int(query.get("limit", ["50"])[0])))
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid limit parameter"})
                return
            with self.server.api_lock:
                items = self.server.pipeline.list_checkpoints(recipe_version=version, limit=limit)
            self._send_json(HTTPStatus.OK, {"checkpoints": items, "count": len(items)})
            return
        if path == "/chlorinator/shards":
            shard_id = query.get("shard_id", [None])[0]
            with self.server.api_lock:
                if shard_id:
                    entry = self.server.pipeline.repository.get_ledger_entry(shard_id)
                    if entry is None:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Shard not found: {shard_id}"})
                        return
                    payload = {
                        "shard_id": entry.shard_id,
                        "status": entry.status,
                        "recipe_version": entry.recipe_version,
                        "rule_revision": entry.rule_revision,
                        "frozen_decisions": [d.as_dict() for d in entry.frozen_decisions],
                    }
                else:
                    version = query.get("recipe_version", [None])[0]
                    entries = self.server.pipeline.repository.list_ledger_entries(recipe_version=version)
                    payload = {
                        "shards": [
                            {
                                "shard_id": e.shard_id,
                                "status": e.status,
                                "recipe_version": e.recipe_version,
                                "rule_revision": e.rule_revision,
                            }
                            for e in entries
                        ],
                        "count": len(entries),
                    }
            self._send_json(HTTPStatus.OK, payload)
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})

    def do_POST(self) -> None:
        path = urlparse(self.path).path.rstrip("/") or "/"
        try:
            body = self._read_json_body()
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON payload: {exc}"})
            return

        if path == "/chlorinator/charges/align":
            charges = body.get("charges")
            if not isinstance(charges, list):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "'charges' must be a JSON array"})
                return
            try:
                with self.server.api_lock:
                    result = self.server.pipeline.align_charge_dicts(
                        raw_charges=charges,
                        idempotency_key=body.get("idempotency_key"),
                        shard_id=body.get("shard_id"),
                        expected_revision=body.get("expected_revision"),
                        slice_size=body.get("slice_size"),
                        window_start_ms=body.get("window_start_ms"),
                        window_end_ms=body.get("window_end_ms"),
                        verify_parity=bool(body.get("verify_parity", False)),
                    )
            except OptimisticLockConflict as exc:
                self._send_json(HTTPStatus.CONFLICT, {
                    "error": str(exc), "expected_revision": exc.expected_revision, "actual_revision": exc.actual_revision
                })
                return
            except IdempotencyConflict as exc:
                self._send_json(HTTPStatus.CONFLICT, {
                    "error": str(exc),
                    "error_type": "idempotency_conflict",
                    "idempotency_key": exc.idempotency_key,
                    "bound_shard_id": exc.stored_shard_id,
                })
                return
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self._send_json(HTTPStatus.OK, result)
            return

        if path == "/chlorinator/shards/retract":
            shard_id = body.get("shard_id")
            if not shard_id or not isinstance(shard_id, str):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "'shard_id' string is required"})
                return
            try:
                with self.server.api_lock:
                    result = self.server.pipeline.retract_shard(shard_id)
            except KeyError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                return
            self._send_json(HTTPStatus.OK, result)
            return

        if path == "/chlorinator/rules":
            try:
                with self.server.api_lock:
                    updated = self.server.pipeline.update_safety_rules(body)
            except (TypeError, ValueError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid safety rule: {exc}"})
                return
            self._send_json(HTTPStatus.OK, {"safety_rule": updated})
            return

        if path == "/chlorinator/reconcile":
            shard_ids = body.get("shard_ids")
            if shard_ids is not None and not isinstance(shard_ids, list):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "'shard_ids' must be a JSON array"})
                return
            with self.server.api_lock:
                report = self.server.pipeline.reconcile_historical_adjudications(
                    shard_ids=[str(s) for s in shard_ids] if shard_ids else None,
                    recipe_version=body.get("recipe_version"),
                    only_committed=bool(body.get("only_committed", True)),
                )
            self._send_json(HTTPStatus.OK, report)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})


def create_http_server(host: str = "127.0.0.1", port: int = 8080, db_path: str = ":memory:") -> ChlorinatorHTTPServer:
    """Build a configured ChlorinatorHTTPServer bound to host:port."""
    return ChlorinatorHTTPServer((host, port), ChlorinatorPipeline(PipelineConfig(db_path=db_path)))


def serve_forever(host: str = "0.0.0.0", port: int = 8080, db_path: str = ":memory:") -> None:
    """Start the HTTP API server until interrupted."""
    server = create_http_server(host=host, port=port, db_path=db_path)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        server.pipeline.close()
