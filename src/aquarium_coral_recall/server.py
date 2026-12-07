"""Pure standard-library HTTP API server (ThreadingHTTPServer) and pure router."""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any, Sequence
from urllib.parse import parse_qs, urlparse

from aquarium_coral_recall.core.reef_sqlite import (
    EmbargoedHoldError,
    HoldIdempotencyConflictError,
    HoldNotFoundError,
    HoldStateConflictError,
    HoldVoucherError,
    InvalidCoralInputError,
    PolicyWindowOverlapError,
    QuotaExhaustedError,
    StalePolicyVersionError,
)
from aquarium_coral_recall.live_freight_policy.contracts import PolicyRolloutRequest
from aquarium_coral_recall.pipeline import CoralRecallPipeline
from aquarium_coral_recall.shipping_quota_hold import HoldRequest

ROUTE_CATALOG: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and active policy hash"},
    {"method": "GET", "path": "/routes", "summary": "List available API routes"},
    {"method": "GET", "path": "/api/v1/reef/policy", "summary": "Inspect active SQLite WAL policy edition"},
    {"method": "GET", "path": "/api/v1/reef/journal", "summary": "Query embargo and policy rollout journal"},
    {"method": "POST", "path": "/api/v1/reef/recall", "summary": "Run multi-lane coral recall and CITES/thermal gate"},
    {"method": "POST", "path": "/api/v1/reef/policy/rollout", "summary": "Commit optimistic-locked policy rollout"},
    {"method": "POST", "path": "/api/v1/reef/demo", "summary": "Execute standard reef demo scenario suite"},
    {"method": "POST", "path": "/api/v1/reef/degraded", "summary": "Execute degraded empty-relevant diagnostic suite"},
    {"method": "POST", "path": "/api/v1/reef/holds", "summary": "Reserve shipping quota (phase-1 hold) with idempotency key"},
    {"method": "POST", "path": "/api/v1/reef/holds/confirm", "summary": "Confirm dispatch and convert held quota to confirmed"},
    {"method": "POST", "path": "/api/v1/reef/holds/release", "summary": "Release an active hold and refund quota"},
    {"method": "POST", "path": "/api/v1/reef/holds/sweep", "summary": "Expire overdue holds and return their quota"},
    {"method": "GET", "path": "/api/v1/reef/holds", "summary": "List holds optionally filtered by lifecycle state"},
    {"method": "GET", "path": "/api/v1/reef/holds/{hold_id}", "summary": "Inspect one hold with remaining quota"},
    {"method": "GET", "path": "/api/v1/reef/quota-pools", "summary": "List SKU and shared CITES permit quota pool balances"},
)


def dispatch_request(
    pipeline: CoralRecallPipeline,
    method: str,
    raw_path: str,
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Pure-function HTTP request dispatcher enabling zero-port-conflict unit tests."""
    parsed = urlparse(raw_path)
    path = parsed.path.rstrip("/") or "/"
    query_params = parse_qs(parsed.query)
    body = payload or {}

    try:
        if method == "GET" and path == "/healthz":
            snap = pipeline.policy_manager.current_policy()
            return HTTPStatus.OK, {
                "status": "ok",
                "service": "aquarium-coral-recall",
                "policy_version": snap.version,
                "policy_hash": snap.policy_hash,
                "catalog_size": len(pipeline.catalog),
            }

        if method == "GET" and path == "/routes":
            return HTTPStatus.OK, {"routes": list(ROUTE_CATALOG)}

        if method == "GET" and path == "/api/v1/reef/policy":
            return HTTPStatus.OK, pipeline.policy_manager.current_policy().to_dict()

        if method == "GET" and path == "/api/v1/reef/journal":
            limit_raw = query_params.get("limit", ["20"])[0]
            limit = max(1, min(100, int(limit_raw)))
            return HTTPStatus.OK, pipeline.journal.get_audit_summary(limit=limit).to_dict()

        if method == "POST" and path == "/api/v1/reef/recall":
            if "query" not in body or "tank" not in body:
                raise InvalidCoralInputError("POST /api/v1/reef/recall requires 'query' and 'tank' fields")
            result = pipeline.run_query(
                query=str(body["query"]),
                tank=dict(body["tank"]),
                route_corridor=str(body.get("route_corridor", "SZ-SH")),
                ship_ts=str(body.get("ship_ts", "2026-12-05T14:00:00Z")),
                scenario_id=str(body.get("scenario_id", "API-RECALL")),
                relevant_skus=body.get("relevant_skus"),
                eval_k=int(body.get("eval_k", 5)),
                record_journal=bool(body.get("record_journal", True)),
            )
            return HTTPStatus.OK, result

        if method == "POST" and path == "/api/v1/reef/policy/rollout":
            if "expected_version" not in body or "edition" not in body:
                raise InvalidCoralInputError("rollout requires 'expected_version' and 'edition'")
            req = PolicyRolloutRequest(
                expected_version=int(body["expected_version"]),
                edition=str(body["edition"]),
                updated_by=str(body.get("updated_by", "api")),
                reason=str(body.get("reason", "API policy update")),
                thermal_embargo_patch=dict(body.get("thermal_embargo_patch", {})),
                cites_gate_patch=dict(body.get("cites_gate_patch", {})),
                bm25_patch=dict(body.get("bm25_patch", {})),
                rrf_calibrator_patch=dict(body.get("rrf_calibrator_patch", {})),
                weather_corridors=body.get("weather_corridors"),
                cites_permits=body.get("cites_permits"),
            )
            receipt = pipeline.policy_manager.rollout_policy(req)
            return HTTPStatus.OK, receipt.to_dict()

        if method == "POST" and path == "/api/v1/reef/demo":
            return HTTPStatus.OK, pipeline.run_demo_suite()

        if method == "POST" and path == "/api/v1/reef/degraded":
            return HTTPStatus.OK, pipeline.run_degraded_suite()

        # ----- M8: two-phase shipping quota holds -----

        if method == "POST" and path == "/api/v1/reef/holds":
            if "idempotency_key" not in body or "sku_id" not in body or "quantity" not in body:
                raise InvalidCoralInputError(
                    "hold request requires 'idempotency_key', 'sku_id', and 'quantity' fields"
                )
            receipt = pipeline.reserve_hold(HoldRequest.from_dict(body))
            return HTTPStatus.OK, receipt

        if method == "POST" and path == "/api/v1/reef/holds/confirm":
            if "hold_id" not in body or "voucher" not in body:
                raise InvalidCoralInputError("confirm requires 'hold_id' and 'voucher' fields")
            return HTTPStatus.OK, pipeline.confirm_hold(
                hold_id=str(body["hold_id"]),
                voucher=str(body["voucher"]),
            )

        if method == "POST" and path == "/api/v1/reef/holds/release":
            if "hold_id" not in body or "voucher" not in body:
                raise InvalidCoralInputError("release requires 'hold_id' and 'voucher' fields")
            return HTTPStatus.OK, pipeline.release_hold(
                hold_id=str(body["hold_id"]),
                voucher=str(body["voucher"]),
                reason=str(body.get("reason", "CLIENT_CANCEL")),
            )

        if method == "POST" and path == "/api/v1/reef/holds/sweep":
            return HTTPStatus.OK, pipeline.sweep_expired_holds()

        if method == "GET" and path == "/api/v1/reef/holds":
            state = query_params.get("state", [None])[0]
            limit = max(1, min(200, int(query_params.get("limit", ["50"])[0])))
            return HTTPStatus.OK, pipeline.list_holds(state=state, limit=limit)

        if method == "GET" and path.startswith("/api/v1/reef/holds/"):
            hold_id = path.rsplit("/", 1)[-1]
            return HTTPStatus.OK, pipeline.get_hold_status(hold_id=hold_id)

        if method == "GET" and path == "/api/v1/reef/quota-pools":
            return HTTPStatus.OK, pipeline.get_quota_pools()

        return HTTPStatus.NOT_FOUND, {"error": "NOT_FOUND", "path": path, "method": method}

    except (StalePolicyVersionError, PolicyWindowOverlapError) as exc:
        return HTTPStatus.CONFLICT, {"error": exc.code, "detail": str(exc)}
    except (QuotaExhaustedError, EmbargoedHoldError) as exc:
        return HTTPStatus.CONFLICT, {
            "error": exc.code,
            "detail": str(exc),
            "available_qty": getattr(exc, "available", None),
        }
    except (HoldStateConflictError, HoldIdempotencyConflictError) as exc:
        return HTTPStatus.CONFLICT, {"error": exc.code, "detail": str(exc)}
    except HoldVoucherError as exc:
        return HTTPStatus.FORBIDDEN, {"error": exc.code, "detail": str(exc)}
    except HoldNotFoundError as exc:
        return HTTPStatus.NOT_FOUND, {"error": exc.code, "detail": str(exc)}
    except (InvalidCoralInputError, ValueError, TypeError, KeyError) as exc:
        return HTTPStatus.UNPROCESSABLE_ENTITY, {"error": "INVALID_INPUT", "detail": str(exc)}


def make_handler(pipeline: CoralRecallPipeline) -> type[BaseHTTPRequestHandler]:
    """Build a request handler bound to a shared CoralRecallPipeline instance."""

    class ReefApiHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = (json.dumps(body, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            status, body = dispatch_request(pipeline, "GET", self.path, None)
            self._send_json(status, body)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw_bytes = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw_bytes.decode("utf-8") or "{}")
            except json.JSONDecodeError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "MALFORMED_JSON", "detail": str(exc)})
                return
            status, body = dispatch_request(pipeline, "POST", self.path, payload)
            self._send_json(status, body)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    return ReefApiHandler


def serve(
    host: str = "0.0.0.0",
    port: int = 8000,
    data_dir: str | None = None,
    config_path: str | None = None,
    db_path: str | None = None,
) -> ThreadingHTTPServer:
    """Create and return a configured ThreadingHTTPServer ready to serve_forever()."""
    pipeline = CoralRecallPipeline(data_dir=data_dir, config_path=config_path, db_path=db_path)
    return ThreadingHTTPServer((host, port), make_handler(pipeline))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Aquarium Coral Recall HTTP API server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--db-path", default=None)
    args = parser.parse_args(argv)

    httpd = serve(
        host=args.host,
        port=args.port,
        data_dir=args.data_dir,
        config_path=args.config,
        db_path=args.db_path,
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
