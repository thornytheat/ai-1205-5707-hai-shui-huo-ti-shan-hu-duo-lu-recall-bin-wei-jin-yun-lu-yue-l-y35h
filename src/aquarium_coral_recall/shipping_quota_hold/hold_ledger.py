"""Pure helpers: deterministic hold ids, HMAC voucher signatures, fingerprints, and expiry math."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import hmac
import json
import uuid

from aquarium_coral_recall.core.reef_sqlite import parse_utc_epoch

# Service-wide key for HMAC hold vouchers. In production this would come from a KMS/secret
# manager; the default keeps the zero-dependency, offline execution guarantee.
DEFAULT_VOUCHER_SECRET = "reef-coral-hold-voucher-v1"


def utc_now_iso() -> str:
    """Return current UTC time as a second-resolution ISO-8601 string with trailing Z."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def iso_from_epoch(epoch_seconds: float) -> str:
    """Format epoch seconds as a UTC ISO-8601 string with trailing Z."""
    return (
        datetime.fromtimestamp(epoch_seconds, tz=timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def compute_expiry(created_iso: str, ttl_seconds: int) -> str:
    """Compute half-open expiry instant (created + ttl) as a UTC ISO-8601 string."""
    created_epoch = parse_utc_epoch(created_iso)
    return iso_from_epoch(created_epoch + ttl_seconds)


def is_expired(expires_at_iso: str, now_iso: str) -> bool:
    """Overdue test using the same half-open convention as permit/weather windows."""
    return parse_utc_epoch(expires_at_iso) <= parse_utc_epoch(now_iso)


def generate_hold_id() -> str:
    """Generate a globally unique, prefixed hold identifier."""
    return f"HOLD-{uuid.uuid4().hex[:16].upper()}"


def build_request_fingerprint(
    sku_id: str,
    quantity: int,
    corridor: str,
    ship_ts: str,
    ttl_seconds: int,
) -> str:
    """Deterministic SHA-256 fingerprint of the business intent behind an idempotency key."""
    canonical = json.dumps(
        {
            "sku_id": sku_id,
            "quantity": int(quantity),
            "corridor": corridor,
            "ship_ts": ship_ts,
            "ttl_seconds": int(ttl_seconds),
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def sign_voucher(
    hold_id: str,
    idempotency_key: str,
    sku_id: str,
    permit_id: str,
    quantity: int,
    expires_at: str,
    secret: str = DEFAULT_VOUCHER_SECRET,
) -> str:
    """Build an HMAC-SHA256 voucher credential binding the hold identity to its quota scope."""
    payload = "|".join(
        (
            hold_id,
            idempotency_key,
            sku_id,
            permit_id,
            str(int(quantity)),
            expires_at,
        )
    )
    digest = hmac.new(secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"RHV1.{hold_id}.{digest[:24]}"


def verify_voucher(
    voucher: str,
    hold_id: str,
    idempotency_key: str,
    sku_id: str,
    permit_id: str,
    quantity: int,
    expires_at: str,
    secret: str = DEFAULT_VOUCHER_SECRET,
) -> bool:
    """Constant-time verification that a presented voucher matches the held quota record."""
    expected = sign_voucher(
        hold_id=hold_id,
        idempotency_key=idempotency_key,
        sku_id=sku_id,
        permit_id=permit_id,
        quantity=quantity,
        expires_at=expires_at,
        secret=secret,
    )
    return hmac.compare_digest(voucher, expected)
