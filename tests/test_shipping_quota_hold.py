"""Unit tests for the shipping_quota_hold (M8) two-phase quota reservation subpackage."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import unittest

from aquarium_coral_recall.cites_embargo_gate import (
    CitesEmbargoGateService,
    CitesPermitRecord,
    EmbargoFilterConfig,
    WeatherCorridorWindow,
)
from aquarium_coral_recall.core.reef_sqlite import (
    EmbargoedHoldError,
    HoldIdempotencyConflictError,
    HoldNotFoundError,
    HoldStateConflictError,
    HoldVoucherError,
    InvalidCoralInputError,
    QuotaExhaustedError,
    ReasonCode,
    ReefSqliteStore,
)
from aquarium_coral_recall.shipping_quota_hold import (
    HoldRequest,
    HoldServiceConfig,
    ShippingQuotaHoldService,
)
from aquarium_coral_recall.shipping_quota_hold.hold_ledger import (
    build_request_fingerprint,
    compute_expiry,
    is_expired,
    sign_voucher,
    verify_voucher,
)
from aquarium_coral_recall.species_bm25_lane import CoralSkuRecord

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_fixtures() -> tuple[list[CoralSkuRecord], list[CitesPermitRecord], list[WeatherCorridorWindow]]:
    cat_raw = json.loads((PROJECT_ROOT / "sample_data" / "coral_catalog.json").read_text(encoding="utf-8"))
    win_raw = json.loads(
        (PROJECT_ROOT / "sample_data" / "cites_and_weather_windows.json").read_text(encoding="utf-8")
    )
    skus = [CoralSkuRecord.from_dict(item) for item in cat_raw["corals"]]
    permits = [CitesPermitRecord.from_dict(item) for item in win_raw["cites_permits"]]
    windows = [WeatherCorridorWindow.from_dict(item) for item in win_raw["weather_corridors"]]
    return skus, permits, windows


class TestHoldLedgerHelpers(unittest.TestCase):
    def test_expiry_uses_half_open_instant(self) -> None:
        self.assertEqual(compute_expiry("2026-12-05T12:00:00Z", 60), "2026-12-05T12:01:00Z")
        self.assertFalse(is_expired("2026-12-05T12:01:00Z", "2026-12-05T12:00:59Z"))
        # Half-open: at the exact expiry instant the hold is already overdue.
        self.assertTrue(is_expired("2026-12-05T12:01:00Z", "2026-12-05T12:01:00Z"))

    def test_fingerprint_deterministic_and_payload_sensitive(self) -> None:
        fp1 = build_request_fingerprint("SKU-1", 2, "SZ-SH", "2026-12-05T14:00:00Z", 60)
        fp2 = build_request_fingerprint("SKU-1", 2, "SZ-SH", "2026-12-05T14:00:00Z", 60)
        fp3 = build_request_fingerprint("SKU-1", 3, "SZ-SH", "2026-12-05T14:00:00Z", 60)
        self.assertEqual(fp1, fp2)
        self.assertNotEqual(fp1, fp3)

    def test_voucher_roundtrip_and_tamper_detection(self) -> None:
        voucher = sign_voucher("HOLD-1", "key-1", "SKU-1", "P-1", 4, "2026-12-05T12:10:00Z")
        self.assertTrue(
            verify_voucher(voucher, "HOLD-1", "key-1", "SKU-1", "P-1", 4, "2026-12-05T12:10:00Z")
        )
        self.assertFalse(
            verify_voucher(voucher, "HOLD-1", "key-1", "SKU-1", "P-1", 5, "2026-12-05T12:10:00Z")
        )
        self.assertFalse(
            verify_voucher("RHV1.HOLD-1.deadbeef", "HOLD-1", "key-1", "SKU-1", "P-1", 4,
                           "2026-12-05T12:10:00Z")
        )


class TestShippingQuotaHoldService(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.skus, self.permits, self.windows = _load_fixtures()
        self.gate = CitesEmbargoGateService(
            self.permits, self.windows, EmbargoFilterConfig(), policy_hash="gate_v1"
        )
        self.store = ReefSqliteStore(self.tmp_dir / "holds.sqlite")
        self.clock = {"now": "2026-12-05T12:00:00Z"}
        self.service = ShippingQuotaHoldService(
            store=self.store,
            catalog=self.skus,
            config=HoldServiceConfig(default_ttl_seconds=600, max_ttl_seconds=3600),
            embargo_gate=self.gate,
            permits=self.permits,
            time_provider=lambda: self.clock["now"],
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _request(self, key: str, sku: str = "CORAL-ACRO-002", qty: int = 1, **kw: object) -> HoldRequest:
        params = {
            "idempotency_key": key,
            "sku_id": sku,
            "quantity": qty,
            "corridor": "SZ-SH",
            "ship_ts": "2026-12-05T14:00:00Z",
        }
        params.update(kw)
        return HoldRequest(**params)  # type: ignore[arg-type]

    def test_bootstrap_registers_sku_and_shared_permit_pools(self) -> None:
        acro_pool = self.service.get_sku_pool("CORAL-ACRO-002")
        self.assertEqual(acro_pool.baseline_cap, 6)
        self.assertEqual(acro_pool.available_qty, 6)
        # CITES-AU-2026-4102 is shared by three catalog SKUs but registered once with cap 120.
        permit_pool = self.service.get_permit_pool("CITES-AU-2026-4102")
        self.assertEqual(permit_pool.baseline_cap, 120)
        self.assertEqual(permit_pool.available_qty, 120)

    def test_reserve_debits_sku_and_permit_and_returns_voucher_with_remaining_quota(self) -> None:
        receipt = self.service.reserve(self._request("k-1", qty=2))
        self.assertEqual(receipt.hold.state, "HOLD")
        self.assertTrue(receipt.voucher.startswith("RHV1."))
        self.assertEqual(receipt.sku_quota.held_qty, 2)
        self.assertEqual(receipt.sku_quota.available_qty, 4)
        self.assertEqual(receipt.permit_quota.held_qty, 2)
        self.assertEqual(receipt.permit_quota.available_qty, 118)
        payload = receipt.to_dict()
        self.assertEqual(payload["remaining_quota"]["sku"]["available_qty"], 4)
        self.assertEqual(payload["remaining_quota"]["permit"]["scope_id"], "CITES-AU-2026-4102")

    def test_idempotent_retry_never_double_debits(self) -> None:
        first = self.service.reserve(self._request("retry-key", qty=2))
        second = self.service.reserve(self._request("retry-key", qty=2))
        self.assertTrue(second.idempotent_replay)
        self.assertEqual(second.hold.hold_id, first.hold.hold_id)
        self.assertEqual(second.voucher, first.voucher)
        # Ledger counters must reflect a single reservation only.
        self.assertEqual(self.service.get_sku_pool("CORAL-ACRO-002").held_qty, 2)
        self.assertEqual(self.service.get_permit_pool("CITES-AU-2026-4102").held_qty, 2)

    def test_same_idempotency_key_with_different_payload_is_conflict(self) -> None:
        self.service.reserve(self._request("dup-key", qty=2))
        with self.assertRaises(HoldIdempotencyConflictError) as ctx:
            self.service.reserve(self._request("dup-key", qty=3))
        self.assertEqual(ctx.exception.code, ReasonCode.HOLD_IDEMPOTENCY_CONFLICT.value)
        self.assertEqual(self.service.get_sku_pool("CORAL-ACRO-002").held_qty, 2)

    def test_sku_harvest_quota_cannot_be_oversold_under_concurrency(self) -> None:
        outcomes: list[str] = []

        def worker(idx: int) -> None:
            try:
                self.service.reserve(self._request(f"race-{idx}", qty=1))
                outcomes.append("ok")
            except QuotaExhaustedError as exc:
                self.assertEqual(exc.code, ReasonCode.HOLD_QUOTA_EXHAUSTED.value)
                outcomes.append("exhausted")

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(outcomes.count("ok"), 6)  # baseline harvest quota is exactly 6
        self.assertEqual(outcomes.count("exhausted"), 14)
        pool = self.service.get_sku_pool("CORAL-ACRO-002")
        self.assertEqual(pool.held_qty, 6)
        self.assertEqual(pool.available_qty, 0)

    def test_shared_permit_pool_cumulative_release_cannot_exceed_cap(self) -> None:
        # Three distinct SKUs share CITES-AU-2026-4102 (cap 120): 6 + 14 + 20 = 40 units.
        r1 = self.service.reserve(self._request("p-1", sku="CORAL-ACRO-002", qty=6))
        r2 = self.service.reserve(self._request("p-2", sku="CORAL-EUPH-008", qty=14))
        r3 = self.service.reserve(self._request("p-3", sku="CORAL-ACAN-011", qty=20))
        permit = self.service.get_permit_pool("CITES-AU-2026-4102")
        self.assertEqual(permit.held_qty, 40)
        self.assertEqual(permit.confirmed_qty, 0)
        self.assertEqual(permit.available_qty, 80)

        confirmed = self.service.confirm(r1.hold_id, r1.voucher)
        self.assertEqual(confirmed.permit_quota.confirmed_qty, 6)
        self.assertEqual(confirmed.permit_quota.held_qty, 34)
        # Confirmed units stay consumed: available remains 80 (120 - 34 held - 6 confirmed).
        self.assertEqual(confirmed.permit_quota.available_qty, 80)

        released = self.service.release(r2.hold_id, r2.voucher)
        self.assertEqual(released.permit_quota.held_qty, 20)
        self.assertEqual(released.permit_quota.available_qty, 94)
        # The third hold keeps its SKU pool independently tracked.
        self.assertEqual(self.service.get_sku_pool("CORAL-ACAN-011").held_qty, 20)

    def test_permit_pool_exhaustion_reports_dedicated_reason(self) -> None:
        # Build a tiny synthetic permit cap below the SKU quota to force permit-first exhaustion.
        tiny_permit = CitesPermitRecord(
            permit_id="CITES-TINY",
            origin_region="Australia-QLD",
            appendix="II",
            status="ACTIVE",
            valid_from="2026-01-01T00:00:00Z",
            valid_until="2027-01-01T00:00:00Z",
            quota_cap=2,
        )
        store2 = ReefSqliteStore(self.tmp_dir / "tiny.sqlite")
        svc2 = ShippingQuotaHoldService(
            store=store2,
            catalog=self.skus,
            config=HoldServiceConfig(),
            embargo_gate=None,
            permits=[*self.permits, tiny_permit],
        )
        # Manually re-register the target SKU against the tiny permit pool.
        target = next(s for s in self.skus if s.sku_id == "CORAL-ACAN-011")
        store2.ensure_quota_pool("PERMIT", "CITES-TINY", 2, self.clock["now"])
        hold_row = {
            "hold_id": "HOLD-TINY-1",
            "idempotency_key": "tiny-1",
            "request_fingerprint": "fp",
            "sku_id": target.sku_id,
            "permit_id": "CITES-TINY",
            "quantity": 3,
            "corridor": "SZ-SH",
            "ship_ts": "2026-12-05T14:00:00Z",
            "expires_at": "2026-12-05T13:00:00Z",
            "voucher": "v",
        }
        ok, code, snapshot = store2.reserve_hold_atomically(hold_row, self.clock["now"])
        self.assertFalse(ok)
        self.assertEqual(code, "PERMIT_EXHAUSTED")
        self.assertEqual(snapshot["available_qty"], 2)

    def test_confirm_converts_held_to_confirmed_consumption(self) -> None:
        reserved = self.service.reserve(self._request("cf-1", qty=3))
        confirmed = self.service.confirm(reserved.hold_id, reserved.voucher)
        self.assertEqual(confirmed.hold.state, "CONFIRMED")
        self.assertEqual(confirmed.sku_quota.held_qty, 0)
        self.assertEqual(confirmed.sku_quota.confirmed_qty, 3)
        self.assertEqual(confirmed.sku_quota.available_qty, 3)  # 6 baseline - 3 confirmed

    def test_release_refunds_both_pools(self) -> None:
        reserved = self.service.reserve(self._request("rl-1", qty=2))
        released = self.service.release(reserved.hold_id, reserved.voucher, reason="BUYER_CANCEL")
        self.assertEqual(released.hold.state, "RELEASED")
        self.assertEqual(released.hold.release_reason, "BUYER_CANCEL")
        self.assertEqual(released.sku_quota.held_qty, 0)
        self.assertEqual(released.sku_quota.available_qty, 6)
        self.assertEqual(released.permit_quota.held_qty, 0)
        self.assertEqual(released.permit_quota.available_qty, 120)

    def test_lifecycle_state_transitions_are_enforced(self) -> None:
        reserved = self.service.reserve(self._request("life-1", qty=1))
        self.service.confirm(reserved.hold_id, reserved.voucher)
        with self.assertRaises(HoldStateConflictError) as ctx:
            self.service.release(reserved.hold_id, reserved.voucher)
        self.assertEqual(ctx.exception.current_state, "CONFIRMED")
        with self.assertRaises(HoldStateConflictError):
            self.service.confirm(reserved.hold_id, reserved.voucher)

    def test_overdue_holds_are_expired_and_quota_returned(self) -> None:
        reserved = self.service.reserve(self._request("ttl-1", qty=4, ttl_seconds=60))
        self.assertEqual(reserved.hold.expires_at, "2026-12-05T12:01:00Z")
        # Before the deadline nothing is swept.
        self.clock["now"] = "2026-12-05T12:00:59Z"
        idle = self.service.sweep_expired()
        self.assertEqual(idle.swept_count, 0)
        # At and after the deadline the hold is returned.
        self.clock["now"] = "2026-12-05T12:01:00Z"
        report = self.service.sweep_expired()
        self.assertEqual(report.swept_count, 1)
        self.assertEqual(report.swept_hold_ids, (reserved.hold_id,))
        pool = self.service.get_sku_pool("CORAL-ACRO-002")
        self.assertEqual(pool.held_qty, 0)
        self.assertEqual(pool.available_qty, 6)
        status = self.service.get_hold_status(reserved.hold_id)
        self.assertEqual(status.hold.state, "EXPIRED")
        self.assertEqual(status.hold.release_reason, "TTL_EXPIRED")
        # A second sweep is a no-op and confirm on the expired hold is rejected.
        self.assertTrue(self.service.sweep_expired().already_idle)
        with self.assertRaises(HoldStateConflictError):
            self.service.confirm(reserved.hold_id, reserved.voucher)

    def test_confirm_auto_expires_overdue_hold_before_state_check(self) -> None:
        reserved = self.service.reserve(self._request("auto-1", qty=1, ttl_seconds=60))
        self.clock["now"] = "2026-12-05T12:02:00Z"
        with self.assertRaises(HoldStateConflictError) as ctx:
            self.service.confirm(reserved.hold_id, reserved.voucher)
        self.assertEqual(ctx.exception.current_state, "EXPIRED")

    def test_voucher_verification_blocks_forged_credentials(self) -> None:
        reserved = self.service.reserve(self._request("v-1", qty=1))
        with self.assertRaises(HoldVoucherError) as ctx:
            self.service.confirm(reserved.hold_id, "RHV1.FORGED.0000000000000000")
        self.assertEqual(ctx.exception.code, ReasonCode.HOLD_VOUCHER_INVALID.value)

    def test_embargoed_sku_cannot_be_held(self) -> None:
        # QD-HRB morning window is a cold-snap embargo; holds must respect the compliance gate.
        with self.assertRaises(EmbargoedHoldError) as ctx:
            self.service.reserve(
                self._request("emb-1", sku="CORAL-ACRO-001", qty=1,
                              corridor="QD-HRB", ship_ts="2026-12-05T06:00:00Z")
            )
        self.assertEqual(ctx.exception.code, ReasonCode.HOLD_SKU_EMBARGOED.value)
        self.assertEqual(self.service.get_sku_pool("CORAL-ACRO-001").held_qty, 0)

    def test_zero_quota_sku_rejected_by_gate_before_ledger_debit(self) -> None:
        with self.assertRaises(EmbargoedHoldError):
            self.service.reserve(self._request("zero-1", sku="CORAL-ACRO-003", qty=1))

    def test_invalid_quantity_and_missing_hold_inputs(self) -> None:
        with self.assertRaises(InvalidCoralInputError) as ctx:
            self.service.reserve(self._request("bad-qty", qty=0))
        self.assertEqual(ctx.exception.code, ReasonCode.HOLD_QUANTITY_INVALID.value)
        with self.assertRaises(InvalidCoralInputError):
            self.service.reserve(self._request("bad-ttl", qty=1, ttl_seconds=-5))
        with self.assertRaises(HoldNotFoundError):
            self.service.get_hold_status("HOLD-DOES-NOT-EXIST")

    def test_unknown_sku_raises_not_found(self) -> None:
        with self.assertRaises(HoldNotFoundError):
            self.service.reserve(self._request("ghost", sku="CORAL-GHOST-999", qty=1))

    def test_ledger_persists_across_store_reopen(self) -> None:
        reserved = self.service.reserve(self._request("persist-1", qty=2))
        self.service.confirm(reserved.hold_id, reserved.voucher)
        reopened_store = ReefSqliteStore(self.tmp_dir / "holds.sqlite")
        reopened = ShippingQuotaHoldService(
            store=reopened_store,
            catalog=self.skus,
            config=HoldServiceConfig(),
            embargo_gate=None,
            permits=self.permits,
        )
        status = reopened.get_hold_status(reserved.hold_id)
        self.assertEqual(status.hold.state, "CONFIRMED")
        self.assertEqual(reopened.get_sku_pool("CORAL-ACRO-002").confirmed_qty, 2)
        self.assertEqual(reopened.get_permit_pool("CITES-AU-2026-4102").confirmed_qty, 2)

    def test_non_cites_soft_coral_holds_sku_pool_without_permit_pool(self) -> None:
        receipt = self.service.reserve(self._request("soft-1", sku="CORAL-ZOAN-013", qty=5))
        self.assertEqual(receipt.hold.permit_id, "")
        self.assertIsNone(receipt.permit_quota)
        self.assertEqual(receipt.sku_quota.held_qty, 5)
        self.assertEqual(receipt.sku_quota.available_qty, 55)


if __name__ == "__main__":
    unittest.main()
