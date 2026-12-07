"""Public contracts for the two-phase shipping quota hold (M8) subpackage."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class HoldServiceConfig:
    """TTL policy governing when an unconfirmed hold is automatically returned."""

    default_ttl_seconds: int = 900
    max_ttl_seconds: int = 86_400

    @classmethod
    def from_policy_dict(cls, policy_payload: dict[str, Any]) -> "HoldServiceConfig":
        section = policy_payload.get("shipping_hold", {})
        default_ttl = int(section.get("default_ttl_seconds", 900))
        max_ttl = int(section.get("max_ttl_seconds", 86_400))
        if default_ttl <= 0 or max_ttl <= 0 or default_ttl > max_ttl:
            raise ValueError(
                "shipping_hold requires 0 < default_ttl_seconds <= max_ttl_seconds"
            )
        return cls(default_ttl_seconds=default_ttl, max_ttl_seconds=max_ttl)


@dataclass(frozen=True)
class HoldRequest:
    """Client request to reserve shipping quota without yet confirming dispatch."""

    idempotency_key: str
    sku_id: str
    quantity: int
    corridor: str = "SZ-SH"
    ship_ts: str = "2026-12-05T14:00:00Z"
    ttl_seconds: int | None = None

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "HoldRequest":
        return cls(
            idempotency_key=str(raw["idempotency_key"]),
            sku_id=str(raw["sku_id"]),
            quantity=int(raw["quantity"]),
            corridor=str(raw.get("corridor", "SZ-SH")),
            ship_ts=str(raw.get("ship_ts", "2026-12-05T14:00:00Z")),
            ttl_seconds=(int(raw["ttl_seconds"]) if raw.get("ttl_seconds") is not None else None),
        )


@dataclass(frozen=True)
class QuotaPoolStatus:
    """Remaining-quota view for one SKU harvest pool or one shared CITES permit pool."""

    scope_type: str
    scope_id: str
    baseline_cap: int
    held_qty: int
    confirmed_qty: int

    @property
    def available_qty(self) -> int:
        """Units still available for new holds: baseline minus held and confirmed consumption."""
        return self.baseline_cap - self.held_qty - self.confirmed_qty

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> "QuotaPoolStatus":
        return cls(
            scope_type=str(row["scope_type"]),
            scope_id=str(row["scope_id"]),
            baseline_cap=int(row["baseline_cap"]),
            held_qty=int(row["held_qty"]),
            confirmed_qty=int(row["confirmed_qty"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope_type": self.scope_type,
            "scope_id": self.scope_id,
            "baseline_cap": self.baseline_cap,
            "held_qty": self.held_qty,
            "confirmed_qty": self.confirmed_qty,
            "available_qty": self.available_qty,
        }


@dataclass(frozen=True)
class ShippingHoldRecord:
    """Lifecycle record of a single two-phase quota reservation."""

    hold_id: str
    idempotency_key: str
    sku_id: str
    permit_id: str
    quantity: int
    state: str
    corridor: str
    ship_ts: str
    expires_at: str
    voucher: str
    created_at: str
    confirmed_at: str | None = None
    released_at: str | None = None
    release_reason: str | None = None

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> "ShippingHoldRecord":
        return cls(
            hold_id=str(row["hold_id"]),
            idempotency_key=str(row["idempotency_key"]),
            sku_id=str(row["sku_id"]),
            permit_id=str(row["permit_id"]),
            quantity=int(row["quantity"]),
            state=str(row["state"]),
            corridor=str(row["corridor"]),
            ship_ts=str(row["ship_ts"]),
            expires_at=str(row["expires_at"]),
            voucher=str(row["voucher"]),
            created_at=str(row["created_at"]),
            confirmed_at=row["confirmed_at"],
            released_at=row["released_at"],
            release_reason=row["release_reason"],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "hold_id": self.hold_id,
            "idempotency_key": self.idempotency_key,
            "sku_id": self.sku_id,
            "permit_id": self.permit_id,
            "quantity": self.quantity,
            "state": self.state,
            "corridor": self.corridor,
            "ship_ts": self.ship_ts,
            "expires_at": self.expires_at,
            "voucher": self.voucher,
            "created_at": self.created_at,
            "confirmed_at": self.confirmed_at,
            "released_at": self.released_at,
            "release_reason": self.release_reason,
        }


@dataclass(frozen=True)
class HoldReceipt:
    """Acknowledgement returned for reserve/confirm/release, carrying voucher and remaining quota."""

    hold: ShippingHoldRecord
    voucher: str
    sku_quota: QuotaPoolStatus
    permit_quota: QuotaPoolStatus | None
    idempotent_replay: bool = False
    action: str = "RESERVE"

    @property
    def hold_id(self) -> str:
        return self.hold.hold_id

    @property
    def state(self) -> str:
        return self.hold.state

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "idempotent_replay": self.idempotent_replay,
            "hold_id": self.hold.hold_id,
            "idempotency_key": self.hold.idempotency_key,
            "sku_id": self.hold.sku_id,
            "permit_id": self.hold.permit_id or None,
            "quantity": self.hold.quantity,
            "state": self.hold.state,
            "corridor": self.hold.corridor,
            "ship_ts": self.hold.ship_ts,
            "voucher": self.voucher,
            "created_at": self.hold.created_at,
            "expires_at": self.hold.expires_at,
            "confirmed_at": self.hold.confirmed_at,
            "released_at": self.hold.released_at,
            "release_reason": self.hold.release_reason,
            "remaining_quota": {
                "sku": self.sku_quota.to_dict(),
                "permit": self.permit_quota.to_dict() if self.permit_quota else None,
            },
        }


@dataclass(frozen=True)
class ExpirySweepReport:
    """Result of an overdue-hold sweep returning reserved quota to the available pool."""

    swept_count: int
    swept_hold_ids: tuple[str, ...] = field(default_factory=tuple)
    already_idle: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "swept_count": self.swept_count,
            "swept_hold_ids": list(self.swept_hold_ids),
            "already_idle": self.already_idle,
        }
