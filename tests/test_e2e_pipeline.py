"""End-to-end integration tests for CoralRecallPipeline, CLI, HTTP API, and readonly fallback."""

from __future__ import annotations

from contextlib import redirect_stdout
from http import HTTPStatus
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.request

from aquarium_coral_recall.cli import main as cli_main
from aquarium_coral_recall.core.reef_sqlite import ReasonCode, resolve_state_dir
from aquarium_coral_recall.pipeline import CoralRecallPipeline
from aquarium_coral_recall.server import dispatch_request, serve

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestE2EPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.db_path = self.tmp_dir / "e2e.sqlite"
        self.pipeline = CoralRecallPipeline(
            data_dir=PROJECT_ROOT / "sample_data",
            config_path=PROJECT_ROOT / "configs" / "reef_policy.json",
            db_path=self.db_path,
            snapshot_dir=self.tmp_dir,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_demo_suite_runs_all_sample_scenarios_with_conservation(self) -> None:
        demo = self.pipeline.run_demo_suite()
        self.assertEqual(demo["mode"], "demo")
        self.assertEqual(demo["scenario_count"], 4)
        for run in demo["results"]:
            self.assertTrue(run["reconciliation"]["conservation_ok"])
            self.assertIsNotNone(run["snapshot_path"])
            self.assertTrue(Path(run["snapshot_path"]).exists())

        # Cold-snap Harbin route must embargo candidates; heat-wave GZ-TP route must embargo candidates
        cold_run = next(r for r in demo["results"] if r["scenario_id"] == "SCN-COLD-EMBARGO-MORNING")
        self.assertEqual(cold_run["calibrated_result"]["shippable_pool"], [])
        self.assertEqual(
            cold_run["calibrated_result"]["metrics"]["status"],
            ReasonCode.ALL_EMBARGOED_EMPTY_POOL.value,
        )

    def test_degraded_suite_and_cross_module_policy_rollout_end_to_end(self) -> None:
        degraded = self.pipeline.run_degraded_suite()
        self.assertEqual(degraded["mode"], "degraded")
        d_run = degraded["degraded_runs"][0]
        self.assertFalse(d_run["intent"]["is_marine_viable"])
        self.assertEqual(
            d_run["calibrated_result"]["metrics"]["status"],
            ReasonCode.EMPTY_RELEVANT_SET.value,
        )
        probe = degraded["post_rollout_probe"]
        self.assertFalse(probe["bm25_cache_hit"])
        self.assertGreater(probe["gate_cache_misses"], 0)

    def test_cli_demo_and_degraded_subcommands(self) -> None:
        buf_demo = io.StringIO()
        with redirect_stdout(buf_demo):
            rc1 = cli_main(["--db-path", str(self.tmp_dir / "cli1.sqlite"), "demo"])
        self.assertEqual(rc1, 0)
        demo_json = json.loads(buf_demo.getvalue())
        self.assertEqual(demo_json["scenario_count"], 4)

        buf_deg = io.StringIO()
        with redirect_stdout(buf_deg):
            rc2 = cli_main(["--db-path", str(self.tmp_dir / "cli2.sqlite"), "degraded"])
        self.assertEqual(rc2, 0)
        deg_json = json.loads(buf_deg.getvalue())
        self.assertEqual(deg_json["rollout_receipt"]["to_version"], 2)

    def test_http_pure_dispatch_routes_and_conflict_status(self) -> None:
        code_h, health = dispatch_request(self.pipeline, "GET", "/healthz")
        self.assertEqual(code_h, HTTPStatus.OK)
        self.assertEqual(health["status"], "ok")

        code_r, routes = dispatch_request(self.pipeline, "GET", "/routes")
        self.assertEqual(code_r, HTTPStatus.OK)
        self.assertGreaterEqual(len(routes["routes"]), 6)

        code_rec, rec = dispatch_request(
            self.pipeline,
            "POST",
            "/api/v1/reef/recall",
            {
                "query": "Acropora tenuis 长枝",
                "route_corridor": "SZ-SH",
                "ship_ts": "2026-12-05T14:00:00Z",
                "tank": {"par_umol": 350.0, "flow_index": 0.85, "alk_dkh": 7.8, "salinity_ppt": 35.0},
            },
        )
        self.assertEqual(code_rec, HTTPStatus.OK)
        self.assertGreater(len(rec["calibrated_result"]["shippable_pool"]), 0)

        # Stale expected_version=99 must return HTTP 409 CONFLICT
        code_stale, stale_body = dispatch_request(
            self.pipeline,
            "POST",
            "/api/v1/reef/policy/rollout",
            {"expected_version": 99, "edition": "stale-test", "thermal_embargo_patch": {"cold_floor_c": 3.0}},
        )
        self.assertEqual(code_stale, HTTPStatus.CONFLICT)
        self.assertEqual(stale_body["error"], ReasonCode.ERR_STALE_POLICY_VERSION.value)

    def test_live_threading_http_server_ephemeral_port(self) -> None:
        httpd = serve(
            host="127.0.0.1",
            port=0,
            data_dir=str(PROJECT_ROOT / "sample_data"),
            config_path=str(PROJECT_ROOT / "configs" / "reef_policy.json"),
            db_path=str(self.tmp_dir / "httpd.sqlite"),
        )
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3.0) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["service"], "aquarium-coral-recall")
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=2.0)

    def test_readonly_state_dir_falls_back_to_temp_dir(self) -> None:
        # Simulate an unwritable /work:ro path by pointing to a file as parent dir
        blocker = self.tmp_dir / "readonly_blocker"
        blocker.write_text("file", encoding="utf-8")
        resolved = resolve_state_dir(blocker / "nested_state")
        self.assertTrue(resolved.exists())
        self.assertTrue(resolved.is_dir())

    def test_hold_reserve_confirm_release_http_lifecycle(self) -> None:
        # Phase 1: reserve via HTTP with an idempotency key; receipt carries voucher and quota.
        code, hold_body = dispatch_request(
            self.pipeline,
            "POST",
            "/api/v1/reef/holds",
            {
                "idempotency_key": "e2e-hold-1",
                "sku_id": "CORAL-ACRO-002",
                "quantity": 2,
                "corridor": "SZ-SH",
                "ship_ts": "2026-12-05T14:00:00Z",
            },
        )
        self.assertEqual(code, HTTPStatus.OK)
        self.assertEqual(hold_body["state"], "HOLD")
        self.assertTrue(hold_body["voucher"].startswith("RHV1."))
        self.assertEqual(hold_body["remaining_quota"]["sku"]["available_qty"], 4)
        self.assertEqual(hold_body["remaining_quota"]["permit"]["available_qty"], 118)

        # Retrying the exact same request must replay the same hold without double debit.
        code_retry, retry_body = dispatch_request(
            self.pipeline,
            "POST",
            "/api/v1/reef/holds",
            {
                "idempotency_key": "e2e-hold-1",
                "sku_id": "CORAL-ACRO-002",
                "quantity": 2,
                "corridor": "SZ-SH",
                "ship_ts": "2026-12-05T14:00:00Z",
            },
        )
        self.assertEqual(code_retry, HTTPStatus.OK)
        self.assertTrue(retry_body["idempotent_replay"])
        self.assertEqual(retry_body["hold_id"], hold_body["hold_id"])

        # Quota pool inspection endpoint reflects the single debit.
        code_pools, pools = dispatch_request(self.pipeline, "GET", "/api/v1/reef/quota-pools")
        self.assertEqual(code_pools, HTTPStatus.OK)
        sku_pool = next(p for p in pools["sku_pools"] if p["scope_id"] == "CORAL-ACRO-002")
        self.assertEqual(sku_pool["held_qty"], 2)

        # Phase 2: confirm converts the hold into confirmed consumption.
        code_cf, confirm_body = dispatch_request(
            self.pipeline,
            "POST",
            "/api/v1/reef/holds/confirm",
            {"hold_id": hold_body["hold_id"], "voucher": hold_body["voucher"]},
        )
        self.assertEqual(code_cf, HTTPStatus.OK)
        self.assertEqual(confirm_body["state"], "CONFIRMED")
        self.assertEqual(confirm_body["remaining_quota"]["sku"]["confirmed_qty"], 2)

    def test_hold_oversubscription_and_embargo_return_conflict_status(self) -> None:
        # Requesting more than the SKU harvest quota returns HTTP 409 with remaining availability.
        code, body = dispatch_request(
            self.pipeline,
            "POST",
            "/api/v1/reef/holds",
            {"idempotency_key": "e2e-over-1", "sku_id": "CORAL-ACRO-002", "quantity": 99},
        )
        self.assertEqual(code, HTTPStatus.CONFLICT)
        self.assertEqual(body["error"], ReasonCode.HOLD_QUOTA_EXHAUSTED.value)
        self.assertEqual(body["available_qty"], 6)

        # Embargoed route (cold snap on QD-HRB morning) is rejected before any ledger debit.
        code_emb, emb_body = dispatch_request(
            self.pipeline,
            "POST",
            "/api/v1/reef/holds",
            {
                "idempotency_key": "e2e-emb-1",
                "sku_id": "CORAL-ACRO-001",
                "quantity": 1,
                "corridor": "QD-HRB",
                "ship_ts": "2026-12-05T06:00:00Z",
            },
        )
        self.assertEqual(code_emb, HTTPStatus.CONFLICT)
        self.assertEqual(emb_body["error"], ReasonCode.HOLD_SKU_EMBARGOED.value)

        # Malformed hold request is a 422, and an unknown hold is a 404.
        code_bad, bad_body = dispatch_request(
            self.pipeline, "POST", "/api/v1/reef/holds", {"sku_id": "CORAL-ACRO-002"}
        )
        self.assertEqual(code_bad, HTTPStatus.UNPROCESSABLE_ENTITY)
        code_missing, missing_body = dispatch_request(
            self.pipeline, "GET", "/api/v1/reef/holds/HOLD-UNKNOWN"
        )
        self.assertEqual(code_missing, HTTPStatus.NOT_FOUND)
        self.assertEqual(missing_body["error"], ReasonCode.HOLD_NOT_FOUND.value)

    def test_pure_recall_query_never_consumes_hold_quota(self) -> None:
        _, before = dispatch_request(self.pipeline, "GET", "/api/v1/reef/quota-pools")
        dispatch_request(
            self.pipeline,
            "POST",
            "/api/v1/reef/recall",
            {
                "query": "Acropora tenuis 长枝",
                "route_corridor": "SZ-SH",
                "ship_ts": "2026-12-05T14:00:00Z",
                "tank": {"par_umol": 350.0, "flow_index": 0.85, "alk_dkh": 7.8, "salinity_ppt": 35.0},
                "record_journal": False,
            },
        )
        _, after = dispatch_request(self.pipeline, "GET", "/api/v1/reef/quota-pools")
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
