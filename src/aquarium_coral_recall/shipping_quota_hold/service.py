"""Facade service for two-phase shipping quota holds with idempotent reserve/confirm/release."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from aquarium_coral_recall.cites_embargo_gate.contracts import CitesPermitRecord
from aquarium_coral_recall.cites_embargo_gate.service import CitesEmbargoGateService
from aquarium_coral_recall.core.reef_sqlite import (
    EmbargoedHoldError,
    HoldIdempotencyConflictError,
    HoldNotFoundError,
    HoldStateConflictError,
    HoldVoucherError,
    InvalidCoralInputError,
    QuotaExhaustedError,
    ReefSqliteStore,
    ReasonCode,
)
from aquarium_coral_recall.shipping_quota_hold.contracts import (
    ExpirySweepReport,
    HoldReceipt,
    HoldRequest,
    HoldServiceConfig,
    QuotaPoolStatus,
    ShippingHoldRecord,
)
from aquarium_coral_recall.shipping_quota_hold.hold_ledger import (
    DEFAULT_VOUCHER_SECRET,
    build_request_fingerprint,
    compute_expiry,
    generate_hold_id,
    is_expired,
    sign_voucher,
    utc_now_iso,
    verify_voucher,
)
from aquarium_coral_recall.species_bm25_lane.contracts import CoralSkuRecord


class ShippingQuotaHoldService:
    """Manages SKU harvest quotas and shared CITES permit pools via reserved-then-confirmed holds."""

    def __init__(
        self,
        store: ReefSqliteStore,
        catalog: list[CoralSkuRecord],
        config: HoldServiceConfig | None = None,
        embargo_gate: CitesEmbargoGateService | None = None,
        permits: list[CitesPermitRecord] | None = None,
        voucher_secret: str = DEFAULT_VOUCHER_SECRET,
        time_provider: Callable[[], str] = utc_now_iso,
    ) -> None:
        self._store = store
        self._catalog = {item.sku_id: item for item in catalog}
        self._config = config or HoldServiceConfig()
        self._gate = embargo_gate
        self._permits = {p.permit_id: p for p in (permits or [])}
        self._secret = voucher_secret
        self._now = time_provider
        self._bootstrap_pools()

    # ------------------------------------------------------------------
    # Pool bootstrap and read views
    # ------------------------------------------------------------------

    def _bootstrap_pools(self) -> None:
        now = self._now()
        for sku in self._catalog.values():
            self._store.ensure_quota_pool("SKU", sku.sku_id, sku.harvest_quota_remaining, now)
        for permit_id, permit in self._permits.items():
            self._store.ensure_quota_pool("PERMIT", permit_id, permit.quota_cap, now)

    def _permit_cap(self, permit_id: str) -> int | None:
        permit = self._permits.get(permit_id)
        return permit.quota_cap if permit is not None else None

    def get_sku_pool(self, sku_id: str) -> QuotaPoolStatus:
        row = self._store.get_quota_pool("SKU", sku_id)
        if row is None:
            raise HoldNotFoundError(sku_id)
        return QuotaPoolStatus.from_row(row)

    def get_permit_pool(self, permit_id: str) -> QuotaPoolStatus:
        row = self._store.get_quota_pool("PERMIT", permit_id)
        if row is None:
            raise HoldNotFoundError(permit_id)
        return QuotaPoolStatus.from_row(row)

    def list_pools(self) -> dict[str, list[dict[str, Any]]]:
        rows = self._store.list_quota_pools()
        sku_rows = [QuotaPoolStatus.from_row(r).to_dict() for r in rows if r["scope_type"] == "SKU"]
        permit_rows = [QuotaPoolStatus.from_row(r).to_dict() for r in rows if r["scope_type"] == "PERMIT"]
        return {"sku_pools": sku_rows, "permit_pools": permit_rows}

    # ------------------------------------------------------------------
    # Phase 1: reserve
    # ------------------------------------------------------------------

    def reserve(self, request: HoldRequest, policy_hash: str = "init") -> HoldReceipt:
        """Reserve quota for a SKU; pure recall queries never call this, so they never consume quota."""
        self._validate_request(request)
        ttl = request.ttl_seconds or self._config.default_ttl_seconds
        ttl = min(ttl, self._config.max_ttl_seconds)
        fingerprint = build_request_fingerprint(
            sku_id=request.sku_id,
            quantity=request.quantity,
            corridor=request.corridor,
            ship_ts=request.ship_ts,
            ttl_seconds=ttl,
        )

        existing = self._store.get_hold_by_idempotency_key(request.idempotency_key)
        if existing is not None:
            return self._replay_or_conflict(existing, fingerprint)

        sku = self._catalog.get(request.sku_id)
        if sku is None:
            raise HoldNotFoundError(request.sku_id)
        self._assert_not_embargoed(sku, request, policy_hash)

        permit_id = sku.permit_id if sku.cites_appendix != "NONE" else ""
        now = self._now()
        expires_at = compute_expiry(now, ttl)
        hold_id = generate_hold_id()
        voucher = sign_voucher(
            hold_id=hold_id,
            idempotency_key=request.idempotency_key,
            sku_id=request.sku_id,
            permit_id=permit_id,
            quantity=request.quantity,
            expires_at=expires_at,
            secret=self._secret,
        )
        hold_payload = {
            "hold_id": hold_id,
            "idempotency_key": request.idempotency_key,
            "request_fingerprint": fingerprint,
            "sku_id": request.sku_id,
            "permit_id": permit_id,
            "quantity": request.quantity,
            "corridor": request.corridor,
            "ship_ts": request.ship_ts,
            "expires_at": expires_at,
            "voucher": voucher,
        }
        ok, code, snapshot = self._store.reserve_hold_atomically(hold_payload, now)
        if not ok:
            if code == "SKU_EXHAUSTED":
                raise QuotaExhaustedError(
                    ReasonCode.HOLD_QUOTA_EXHAUSTED,
                    scope="SKU",
                    scope_id=request.sku_id,
                    requested=request.quantity,
                    available=int((snapshot or {}).get("available_qty", 0)),
                )
            if code == "PERMIT_EXHAUSTED":
                raise QuotaExhaustedError(
                    ReasonCode.HOLD_PERMIT_POOL_EXHAUSTED,
                    scope="PERMIT",
                    scope_id=permit_id,
                    requested=request.quantity,
                    available=int((snapshot or {}).get("available_qty", 0)),
                )
            raise InvalidCoralInputError(f"quota pool not initialized for sku={request.sku_id}")

        return self._build_receipt(hold_id, action="RESERVE", idempotent_replay=False)

    def _replay_or_conflict(self, existing_row: dict[str, Any], fingerprint: str) -> HoldReceipt:
        if str(existing_row["request_fingerprint"]) != fingerprint:
            raise HoldIdempotencyConflictError(str(existing_row["idempotency_key"]))
        return self._build_receipt(
            str(existing_row["hold_id"]),
            action="RESERVE",
            idempotent_replay=True,
        )

    # ------------------------------------------------------------------
    # Phase 2a: confirm dispatch
    # ------------------------------------------------------------------

    def confirm(self, hold_id: str, voucher: str) -> HoldReceipt:
        """Confirm shipment: held units become confirmed consumption and leave the available pool."""
        row = self._load_and_verify(hold_id, voucher)
        self._expire_if_overdue(row)
        if str(row["state"]) != "HOLD":
            raise HoldStateConflictError(hold_id, str(row["state"]), "CONFIRM")
        updated = self._store.transition_hold(
            hold_id=hold_id,
            expected_state="HOLD",
            target_state="CONFIRMED",
            now_iso=self._now(),
        )
        if updated is None:
            raise HoldNotFoundError(hold_id)
        return self._build_receipt(hold_id, action="CONFIRM", idempotent_replay=False)

    # ------------------------------------------------------------------
    # Phase 2b: explicit release
    # ------------------------------------------------------------------

    def release(self, hold_id: str, voucher: str, reason: str = "CLIENT_CANCEL") -> HoldReceipt:
        """Release an active hold early; reserved units are refunded to both quota pools."""
        row = self._load_and_verify(hold_id, voucher)
        if str(row["state"]) != "HOLD":
            raise HoldStateConflictError(hold_id, str(row["state"]), "RELEASE")
        updated = self._store.transition_hold(
            hold_id=hold_id,
            expected_state="HOLD",
            target_state="RELEASED",
            now_iso=self._now(),
            release_reason=reason,
        )
        if updated is None:
            raise HoldNotFoundError(hold_id)
        return self._build_receipt(hold_id, action="RELEASE", idempotent_replay=False)

    # ------------------------------------------------------------------
    # Overdue sweep and lookups
    # ------------------------------------------------------------------

    def sweep_expired(self) -> ExpirySweepReport:
        """Expire every overdue HOLD and return its quota units to the available pool."""
        now = self._now()
        expired_rows = self._store.list_expired_holds(now)
        swept: list[str] = []
        for row in expired_rows:
            updated = self._store.transition_hold(
                hold_id=str(row["hold_id"]),
                expected_state="HOLD",
                target_state="EXPIRED",
                now_iso=now,
                release_reason="TTL_EXPIRED",
            )
            if updated is not None and str(updated["state"]) == "EXPIRED":
                swept.append(str(row["hold_id"]))
        return ExpirySweepReport(
            swept_count=len(swept),
            swept_hold_ids=tuple(swept),
            already_idle=not swept,
        )

    def get_hold_status(self, hold_id: str) -> HoldReceipt:
        """Read a hold plus current remaining quota without mutating any ledger counters."""
        row = self._store.get_hold(hold_id)
        if row is None:
            raise HoldNotFoundError(hold_id)
        return self._build_receipt(hold_id, action="STATUS", idempotent_replay=False)

    def list_holds(self, state: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        """List hold lifecycle records, optionally filtered by state."""
        return [ShippingHoldRecord.from_row(r).to_dict() for r in self._store.list_holds(state=state, limit=limit)]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _validate_request(self, request: HoldRequest) -> None:
        if not request.idempotency_key or not request.idempotency_key.strip():
            raise InvalidCoralInputError("idempotency_key is required")
        if request.quantity <= 0:
            raise InvalidCoralInputError(
                f"{ReasonCode.HOLD_QUANTITY_INVALID.value}: quantity must be a positive integer",
                code=ReasonCode.HOLD_QUANTITY_INVALID,
            )
        if request.ttl_seconds is not None and request.ttl_seconds <= 0:
            raise InvalidCoralInputError(
                f"{ReasonCode.HOLD_QUANTITY_INVALID.value}: ttl_seconds must be positive",
                code=ReasonCode.HOLD_QUANTITY_INVALID,
            )

    def _assert_not_embargoed(
        self,
        sku: CoralSkuRecord,
        request: HoldRequest,
        policy_hash: str,
    ) -> None:
        if self._gate is None:
            return
        report = self._gate.evaluate_batch(
            skus=[sku],
            corridor=request.corridor,
            ship_ts=request.ship_ts,
            policy_hash=policy_hash,
        )
        if sku.sku_id not in report.passable_sku_ids:
            decision = next((d for d in report.decisions if d.sku_id == sku.sku_id), None)
            reason = decision.primary_reason if decision is not None else "UNKNOWN_EMBARGO"
            raise EmbargoedHoldError(sku.sku_id, reason)

    def _load_and_verify(self, hold_id: str, voucher: str) -> dict[str, Any]:
        row = self._store.get_hold(hold_id)
        if row is None:
            raise HoldNotFoundError(hold_id)
        valid = verify_voucher(
            voucher=voucher,
            hold_id=str(row["hold_id"]),
            idempotency_key=str(row["idempotency_key"]),
            sku_id=str(row["sku_id"]),
            permit_id=str(row["permit_id"]),
            quantity=int(row["quantity"]),
            expires_at=str(row["expires_at"]),
            secret=self._secret,
        )
        if not valid:
            raise HoldVoucherError(hold_id)
        return row

    def _expire_if_overdue(self, row: dict[str, Any]) -> None:
        if str(row["state"]) == "HOLD" and is_expired(str(row["expires_at"]), self._now()):
            self._store.transition_hold(
                hold_id=str(row["hold_id"]),
                expected_state="HOLD",
                target_state="EXPIRED",
                now_iso=self._now(),
                release_reason="TTL_EXPIRED",
            )
            refreshed = self._store.get_hold(str(row["hold_id"]))
            if refreshed is not None:
                row.clear()
                row.update(refreshed)

    def _build_receipt(
        self,
        hold_id: str,
        action: str,
        idempotent_replay: bool,
    ) -> HoldReceipt:
        row = self._store.get_hold(hold_id)
        if row is None:
            raise HoldNotFoundError(hold_id)
        hold = ShippingHoldRecord.from_row(row)
        sku_row = self._store.get_quota_pool("SKU", hold.sku_id)
        if sku_row is None:
            raise HoldNotFoundError(hold.sku_id)
        sku_pool = QuotaPoolStatus.from_row(sku_row)
        permit_pool = None
        if hold.permit_id:
            permit_row = self._store.get_quota_pool("PERMIT", hold.permit_id)
            if permit_row is not None:
                permit_pool = QuotaPoolStatus.from_row(permit_row)
        return HoldReceipt(
            hold=hold,
            voucher=hold.voucher,
            sku_quota=sku_pool,
            permit_quota=permit_pool,
            idempotent_replay=idempotent_replay,
            action=action,
        )
