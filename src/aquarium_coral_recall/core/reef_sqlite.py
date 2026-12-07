"""SQLite WAL state store, atomic JSON persistence, and deterministic policy hashing."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile
from typing import Any


class ReasonCode(str, Enum):
    """Canonical decision and diagnostic reason codes across the coral recall pipeline."""

    PASS_LIVE_SHIP = "PASS_LIVE_SHIP"
    PASS_WITH_INSULATED_PACK = "PASS_WITH_INSULATED_PACK"
    PASS_WITH_COLD_PACK = "PASS_WITH_COLD_PACK"
    CITES_PERMIT_REVOKED = "CITES_PERMIT_REVOKED"
    CITES_PERMIT_MISSING = "CITES_PERMIT_MISSING"
    CITES_WINDOW_INACTIVE = "CITES_WINDOW_INACTIVE"
    THERMAL_COLD_SNAP = "THERMAL_COLD_SNAP"
    THERMAL_HEAT_WAVE = "THERMAL_HEAT_WAVE"
    HARVEST_QUOTA_EXHAUSTED = "HARVEST_QUOTA_EXHAUSTED"
    ORIGIN_QUARANTINE_HOLD = "ORIGIN_QUARANTINE_HOLD"
    TANK_COMPAT_WARNING = "TANK_COMPAT_WARNING"
    EMPTY_RELEVANT_SET = "EMPTY_RELEVANT_SET"
    ALL_EMBARGOED_EMPTY_POOL = "ALL_EMBARGOED_EMPTY_POOL"
    ERR_STALE_POLICY_VERSION = "ERR_STALE_POLICY_VERSION"
    ERR_POLICY_WINDOW_OVERLAP = "ERR_POLICY_WINDOW_OVERLAP"
    HOLD_QUOTA_EXHAUSTED = "HOLD_QUOTA_EXHAUSTED"
    HOLD_PERMIT_POOL_EXHAUSTED = "HOLD_PERMIT_POOL_EXHAUSTED"
    HOLD_SKU_EMBARGOED = "HOLD_SKU_EMBARGOED"
    HOLD_NOT_FOUND = "HOLD_NOT_FOUND"
    HOLD_STATE_CONFLICT = "HOLD_STATE_CONFLICT"
    HOLD_VOUCHER_INVALID = "HOLD_VOUCHER_INVALID"
    HOLD_IDEMPOTENCY_CONFLICT = "HOLD_IDEMPOTENCY_CONFLICT"
    HOLD_QUANTITY_INVALID = "HOLD_QUANTITY_INVALID"


class StalePolicyVersionError(RuntimeError):
    """Raised when a policy rollout supplies an outdated optimistic lock version."""

    def __init__(self, expected_version: int, actual_version: int) -> None:
        self.code = ReasonCode.ERR_STALE_POLICY_VERSION.value
        self.expected_version = expected_version
        self.actual_version = actual_version
        super().__init__(
            f"{self.code}: expected version {expected_version}, current WAL version is {actual_version}"
        )


class PolicyWindowOverlapError(ValueError):
    """Raised when two half-open policy or permit windows overlap for the same key."""

    def __init__(self, key: str, existing_id: str, incoming_id: str) -> None:
        self.code = ReasonCode.ERR_POLICY_WINDOW_OVERLAP.value
        self.key = key
        self.existing_id = existing_id
        self.incoming_id = incoming_id
        super().__init__(
            f"{self.code}: key={key} window {incoming_id} overlaps existing {existing_id}"
        )


class InvalidCoralInputError(ValueError):
    """Raised when query, tank, or policy payload fails structural validation."""

    def __init__(self, detail: str, code: ReasonCode | None = None) -> None:
        self.code = code.value if code is not None else "INVALID_INPUT"
        super().__init__(detail)


class QuotaHoldError(RuntimeError):
    """Base class for two-phase shipping reservation (hold) failures."""

    def __init__(self, code: ReasonCode, detail: str) -> None:
        self.code = code.value
        super().__init__(f"{self.code}: {detail}")


class QuotaExhaustedError(QuotaHoldError):
    """Raised when a hold request exceeds the SKU harvest quota or shared CITES permit pool."""

    def __init__(self, code: ReasonCode, scope: str, scope_id: str, requested: int, available: int) -> None:
        self.scope = scope
        self.scope_id = scope_id
        self.requested = requested
        self.available = available
        super().__init__(
            code,
            f"{scope}={scope_id} requested {requested} but only {available} quota units remain available",
        )


class HoldStateConflictError(QuotaHoldError):
    """Raised when confirm/release is attempted on a hold in an incompatible lifecycle state."""

    def __init__(self, hold_id: str, current_state: str, attempted_action: str) -> None:
        self.hold_id = hold_id
        self.current_state = current_state
        self.attempted_action = attempted_action
        super().__init__(
            ReasonCode.HOLD_STATE_CONFLICT,
            f"hold={hold_id} is in state {current_state}, cannot apply action {attempted_action}",
        )


class HoldNotFoundError(QuotaHoldError):
    """Raised when a hold id or idempotency key cannot be resolved."""

    def __init__(self, hold_id: str) -> None:
        self.hold_id = hold_id
        super().__init__(ReasonCode.HOLD_NOT_FOUND, f"hold={hold_id} does not exist")


class HoldVoucherError(QuotaHoldError):
    """Raised when a presented hold voucher credential fails signature verification."""

    def __init__(self, hold_id: str) -> None:
        self.hold_id = hold_id
        super().__init__(ReasonCode.HOLD_VOUCHER_INVALID, f"voucher signature invalid for hold={hold_id}")


class HoldIdempotencyConflictError(QuotaHoldError):
    """Raised when an idempotency key is reused with a different request payload."""

    def __init__(self, idempotency_key: str) -> None:
        self.idempotency_key = idempotency_key
        super().__init__(
            ReasonCode.HOLD_IDEMPOTENCY_CONFLICT,
            f"idempotency_key={idempotency_key} already exists with a different request fingerprint",
        )


class EmbargoedHoldError(QuotaHoldError):
    """Raised when a hold targets a SKU currently blocked by the CITES/thermal compliance gate."""

    def __init__(self, sku_id: str, reason: str) -> None:
        self.sku_id = sku_id
        self.reason = reason
        super().__init__(
            ReasonCode.HOLD_SKU_EMBARGOED,
            f"sku={sku_id} blocked by compliance gate ({reason})",
        )


def resolve_state_dir(preferred: str | Path | None = None) -> Path:
    """Resolve a writable state directory, falling back to temp dir if workspace is read-only."""
    candidates: list[Path] = []
    if preferred is not None:
        candidates.append(Path(preferred))
    env_dir = os.environ.get("REEF_STATE_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(Path(tempfile.gettempdir()) / "aquarium_coral_recall")
    for cand in candidates:
        try:
            cand.mkdir(parents=True, exist_ok=True)
            probe = cand / ".write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            return cand
        except OSError:
            continue
    fallback = Path(tempfile.mkdtemp(prefix="aquarium_coral_recall_"))
    return fallback


def atomic_write_json(target_path: Path, payload: dict[str, Any]) -> Path:
    """Atomically write JSON payload via temporary file rename in the same directory."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=str(target_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return target_path


def compute_policy_hash(policy_payload: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 fingerprint for policy and calibration configs."""
    canonical = json.dumps(policy_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def parse_utc_epoch(timestamp_str: str) -> float:
    """Parse an ISO-8601 timestamp string into normalized UTC epoch seconds."""
    text = timestamp_str.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.timestamp()


class ReefSqliteStore:
    """SQLite WAL state store managing policy editions, cache invalidation logs, and recall journals."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        if db_path is None:
            state_dir = resolve_state_dir()
            self.db_path = state_dir / "reef_state.sqlite"
        else:
            candidate = Path(db_path)
            writable_parent = resolve_state_dir(candidate.parent)
            self.db_path = writable_parent / candidate.name
        self._init_schema()

    def connect(self) -> sqlite3.Connection:
        """Open a SQLite connection configured with WAL mode and busy timeout."""
        conn = sqlite3.connect(str(self.db_path), timeout=5.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
        except sqlite3.DatabaseError:
            conn.execute("PRAGMA journal_mode=DELETE;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS policy_editions (
                    version INTEGER PRIMARY KEY,
                    edition TEXT NOT NULL,
                    policy_hash TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_by TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS embargo_journal (
                    entry_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_type TEXT NOT NULL,
                    scenario_id TEXT NOT NULL,
                    policy_version INTEGER NOT NULL,
                    policy_hash TEXT NOT NULL,
                    pass_count INTEGER NOT NULL,
                    embargo_count INTEGER NOT NULL,
                    summary_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cache_invalidations (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    from_version INTEGER NOT NULL,
                    to_version INTEGER NOT NULL,
                    new_policy_hash TEXT NOT NULL,
                    invalidated_modules TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS quota_pools (
                    scope_type TEXT NOT NULL,
                    scope_id TEXT NOT NULL,
                    baseline_cap INTEGER NOT NULL,
                    held_qty INTEGER NOT NULL DEFAULT 0,
                    confirmed_qty INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (scope_type, scope_id)
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS shipping_holds (
                    hold_id TEXT PRIMARY KEY,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    request_fingerprint TEXT NOT NULL,
                    sku_id TEXT NOT NULL,
                    permit_id TEXT NOT NULL,
                    quantity INTEGER NOT NULL,
                    state TEXT NOT NULL,
                    corridor TEXT NOT NULL,
                    ship_ts TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    voucher TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    confirmed_at TEXT,
                    released_at TEXT,
                    release_reason TEXT
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_shipping_holds_state ON shipping_holds(state, expires_at);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_shipping_holds_sku ON shipping_holds(sku_id, state);"
            )

    def get_latest_policy(self) -> dict[str, Any] | None:
        """Return the highest-versioned policy edition from SQLite WAL."""
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT version, edition, policy_hash, payload_json, updated_by, updated_at
                FROM policy_editions
                ORDER BY version DESC
                LIMIT 1;
                """
            ).fetchone()
            if row is None:
                return None
            return {
                "version": int(row["version"]),
                "edition": str(row["edition"]),
                "policy_hash": str(row["policy_hash"]),
                "payload": json.loads(str(row["payload_json"])),
                "updated_by": str(row["updated_by"]),
                "updated_at": str(row["updated_at"]),
            }

    def commit_policy_edition(
        self,
        expected_version: int,
        edition: str,
        payload: dict[str, Any],
        updated_by: str,
        updated_at: str,
    ) -> dict[str, Any]:
        """Atomically commit a new policy version using optimistic version locking."""
        policy_hash = compute_policy_hash(payload)
        serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        conn = self.connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            row = conn.execute("SELECT COALESCE(MAX(version), 0) AS max_ver FROM policy_editions;").fetchone()
            current_version = int(row["max_ver"]) if row is not None else 0
            if expected_version != current_version:
                conn.execute("ROLLBACK;")
                raise StalePolicyVersionError(expected_version, current_version)
            next_version = current_version + 1
            conn.execute(
                """
                INSERT INTO policy_editions (version, edition, policy_hash, payload_json, updated_by, updated_at)
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                (next_version, edition, policy_hash, serialized, updated_by, updated_at),
            )
            conn.execute("COMMIT;")
            return {
                "version": next_version,
                "edition": edition,
                "policy_hash": policy_hash,
                "payload": payload,
                "updated_by": updated_by,
                "updated_at": updated_at,
            }
        except Exception:
            try:
                conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    def record_invalidation(
        self,
        from_version: int,
        to_version: int,
        new_policy_hash: str,
        invalidated_modules: list[str],
        reason: str,
        created_at: str,
    ) -> None:
        """Persist a cross-module cache invalidation audit row."""
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute(
                """
                INSERT INTO cache_invalidations (
                    from_version, to_version, new_policy_hash, invalidated_modules, reason, created_at
                ) VALUES (?, ?, ?, ?, ?, ?);
                """,
                (
                    from_version,
                    to_version,
                    new_policy_hash,
                    json.dumps(invalidated_modules, ensure_ascii=False),
                    reason,
                    created_at,
                ),
            )
            conn.execute("COMMIT;")

    def append_journal_entry(
        self,
        event_type: str,
        scenario_id: str,
        policy_version: int,
        policy_hash: str,
        pass_count: int,
        embargo_count: int,
        summary: dict[str, Any],
        created_at: str,
    ) -> int:
        """Append an immutable embargo/recall journal entry and return its row id."""
        payload = json.dumps(summary, ensure_ascii=False, sort_keys=True)
        conn = self.connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            cur = conn.execute(
                """
                INSERT INTO embargo_journal (
                    event_type, scenario_id, policy_version, policy_hash,
                    pass_count, embargo_count, summary_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    event_type,
                    scenario_id,
                    policy_version,
                    policy_hash,
                    pass_count,
                    embargo_count,
                    payload,
                    created_at,
                ),
            )
            entry_id = int(cur.lastrowid or 0)
            conn.execute("COMMIT;")
            return entry_id
        finally:
            conn.close()

    def list_journal_entries(self, limit: int = 20) -> list[dict[str, Any]]:
        """Read recent embargo and recall journal entries in descending order."""
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT entry_id, event_type, scenario_id, policy_version, policy_hash,
                       pass_count, embargo_count, summary_json, created_at
                FROM embargo_journal
                ORDER BY entry_id DESC
                LIMIT ?;
                """,
                (max(1, limit),),
            ).fetchall()
            return [
                {
                    "entry_id": int(r["entry_id"]),
                    "event_type": str(r["event_type"]),
                    "scenario_id": str(r["scenario_id"]),
                    "policy_version": int(r["policy_version"]),
                    "policy_hash": str(r["policy_hash"]),
                    "pass_count": int(r["pass_count"]),
                    "embargo_count": int(r["embargo_count"]),
                    "summary": json.loads(str(r["summary_json"])),
                    "created_at": str(r["created_at"]),
                }
                for r in rows
            ]

    def list_invalidations(self, limit: int = 20) -> list[dict[str, Any]]:
        """Read recent cache invalidation audit records."""
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT event_id, from_version, to_version, new_policy_hash,
                       invalidated_modules, reason, created_at
                FROM cache_invalidations
                ORDER BY event_id DESC
                LIMIT ?;
                """,
                (max(1, limit),),
            ).fetchall()
            return [
                {
                    "event_id": int(r["event_id"]),
                    "from_version": int(r["from_version"]),
                    "to_version": int(r["to_version"]),
                    "new_policy_hash": str(r["new_policy_hash"]),
                    "invalidated_modules": json.loads(str(r["invalidated_modules"])),
                    "reason": str(r["reason"]),
                    "created_at": str(r["created_at"]),
                }
                for r in rows
            ]

    # ------------------------------------------------------------------
    # M8: two-phase shipping quota holds
    # ------------------------------------------------------------------

    def ensure_quota_pool(self, scope_type: str, scope_id: str, baseline_cap: int, now_iso: str) -> None:
        """Idempotently register a quota pool (SKU harvest quota or shared CITES permit cap)."""
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute(
                """
                INSERT INTO quota_pools (scope_type, scope_id, baseline_cap, held_qty, confirmed_qty, updated_at)
                VALUES (?, ?, ?, 0, 0, ?)
                ON CONFLICT(scope_type, scope_id) DO NOTHING;
                """,
                (scope_type, scope_id, int(baseline_cap), now_iso),
            )
            conn.execute("COMMIT;")

    def get_quota_pool(self, scope_type: str, scope_id: str) -> dict[str, int] | None:
        """Read a single quota pool ledger row."""
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT scope_type, scope_id, baseline_cap, held_qty, confirmed_qty, updated_at
                FROM quota_pools WHERE scope_type = ? AND scope_id = ?;
                """,
                (scope_type, scope_id),
            ).fetchone()
            if row is None:
                return None
            return {
                "scope_type": str(row["scope_type"]),
                "scope_id": str(row["scope_id"]),
                "baseline_cap": int(row["baseline_cap"]),
                "held_qty": int(row["held_qty"]),
                "confirmed_qty": int(row["confirmed_qty"]),
                "updated_at": str(row["updated_at"]),
            }

    def list_quota_pools(self) -> list[dict[str, Any]]:
        """Read all registered quota pool ledger rows."""
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT scope_type, scope_id, baseline_cap, held_qty, confirmed_qty, updated_at
                FROM quota_pools ORDER BY scope_type, scope_id;
                """
            ).fetchall()
            return [
                {
                    "scope_type": str(r["scope_type"]),
                    "scope_id": str(r["scope_id"]),
                    "baseline_cap": int(r["baseline_cap"]),
                    "held_qty": int(r["held_qty"]),
                    "confirmed_qty": int(r["confirmed_qty"]),
                    "updated_at": str(r["updated_at"]),
                }
                for r in rows
            ]

    def get_hold_by_idempotency_key(self, idempotency_key: str) -> dict[str, Any] | None:
        """Look up a hold by its client-supplied idempotency key."""
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM shipping_holds WHERE idempotency_key = ?;",
                (idempotency_key,),
            ).fetchone()
            return dict(row) if row is not None else None

    def get_hold(self, hold_id: str) -> dict[str, Any] | None:
        """Look up a hold by its system-generated hold id."""
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM shipping_holds WHERE hold_id = ?;", (hold_id,)).fetchone()
            return dict(row) if row is not None else None

    def list_holds(self, state: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        """List holds optionally filtered by lifecycle state."""
        with self.connect() as conn:
            if state is None:
                rows = conn.execute(
                    "SELECT * FROM shipping_holds ORDER BY rowid DESC LIMIT ?;",
                    (max(1, limit),),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM shipping_holds WHERE state = ? ORDER BY rowid DESC LIMIT ?;",
                    (state, max(1, limit)),
                ).fetchall()
            return [dict(r) for r in rows]

    def list_expired_holds(self, now_iso: str) -> list[dict[str, Any]]:
        """Return active holds whose half-open expiry instant has passed (expires_at <= now)."""
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM shipping_holds WHERE state = 'HOLD' AND expires_at <= ? ORDER BY rowid;",
                (now_iso,),
            ).fetchall()
            return [dict(r) for r in rows]

    def reserve_hold_atomically(self, hold: dict[str, Any], now_iso: str) -> tuple[bool, str, dict[str, int] | None]:
        """Check both quota pools and debit them together with the hold insert in one WAL transaction.

        Returns ``(ok, code, snapshot)`` where ``code`` is one of
        ``OK`` / ``SKU_EXHAUSTED`` / ``PERMIT_EXHAUSTED`` / ``POOL_MISSING`` and
        ``snapshot`` reports the offending pool's cap/held/confirmed counters.
        """
        conn = self.connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            sku_row = conn.execute(
                "SELECT baseline_cap, held_qty, confirmed_qty FROM quota_pools "
                "WHERE scope_type = 'SKU' AND scope_id = ?;",
                (hold["sku_id"],),
            ).fetchone()
            if sku_row is None:
                conn.execute("ROLLBACK;")
                return False, "POOL_MISSING", None

            sku_available = int(sku_row["baseline_cap"]) - int(sku_row["held_qty"]) - int(sku_row["confirmed_qty"])
            if sku_available < int(hold["quantity"]):
                conn.execute("ROLLBACK;")
                return False, "SKU_EXHAUSTED", {
                    "baseline_cap": int(sku_row["baseline_cap"]),
                    "held_qty": int(sku_row["held_qty"]),
                    "confirmed_qty": int(sku_row["confirmed_qty"]),
                    "available_qty": sku_available,
                }

            permit_snapshot: dict[str, int] | None = None
            if hold["permit_id"]:
                permit_row = conn.execute(
                    "SELECT baseline_cap, held_qty, confirmed_qty FROM quota_pools "
                    "WHERE scope_type = 'PERMIT' AND scope_id = ?;",
                    (hold["permit_id"],),
                ).fetchone()
                if permit_row is None:
                    conn.execute("ROLLBACK;")
                    return False, "POOL_MISSING", None
                permit_available = (
                    int(permit_row["baseline_cap"])
                    - int(permit_row["held_qty"])
                    - int(permit_row["confirmed_qty"])
                )
                if permit_available < int(hold["quantity"]):
                    conn.execute("ROLLBACK;")
                    return False, "PERMIT_EXHAUSTED", {
                        "baseline_cap": int(permit_row["baseline_cap"]),
                        "held_qty": int(permit_row["held_qty"]),
                        "confirmed_qty": int(permit_row["confirmed_qty"]),
                        "available_qty": permit_available,
                    }
                permit_snapshot = {
                    "baseline_cap": int(permit_row["baseline_cap"]),
                    "held_qty": int(permit_row["held_qty"]),
                    "confirmed_qty": int(permit_row["confirmed_qty"]),
                    "available_qty": permit_available,
                }

            conn.execute(
                """
                INSERT INTO shipping_holds (
                    hold_id, idempotency_key, request_fingerprint, sku_id, permit_id, quantity,
                    state, corridor, ship_ts, expires_at, voucher, created_at,
                    confirmed_at, released_at, release_reason
                ) VALUES (?, ?, ?, ?, ?, ?, 'HOLD', ?, ?, ?, ?, ?, NULL, NULL, NULL);
                """,
                (
                    hold["hold_id"],
                    hold["idempotency_key"],
                    hold["request_fingerprint"],
                    hold["sku_id"],
                    hold["permit_id"],
                    int(hold["quantity"]),
                    hold["corridor"],
                    hold["ship_ts"],
                    hold["expires_at"],
                    hold["voucher"],
                    now_iso,
                ),
            )
            conn.execute(
                "UPDATE quota_pools SET held_qty = held_qty + ?, updated_at = ? "
                "WHERE scope_type = 'SKU' AND scope_id = ?;",
                (int(hold["quantity"]), now_iso, hold["sku_id"]),
            )
            if hold["permit_id"]:
                conn.execute(
                    "UPDATE quota_pools SET held_qty = held_qty + ?, updated_at = ? "
                    "WHERE scope_type = 'PERMIT' AND scope_id = ?;",
                    (int(hold["quantity"]), now_iso, hold["permit_id"]),
                )
            conn.execute("COMMIT;")
            return True, "OK", permit_snapshot
        except Exception:
            try:
                conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    def transition_hold(
        self,
        hold_id: str,
        expected_state: str,
        target_state: str,
        now_iso: str,
        release_reason: str | None = None,
    ) -> dict[str, Any] | None:
        """Atomically transition a hold state and settle held quota (confirm converts, release refunds)."""
        conn = self.connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            row = conn.execute(
                "SELECT * FROM shipping_holds WHERE hold_id = ?;",
                (hold_id,),
            ).fetchone()
            if row is None:
                conn.execute("ROLLBACK;")
                return None
            if str(row["state"]) != expected_state:
                conn.execute("ROLLBACK;")
                return dict(row)
            qty = int(row["quantity"])
            sku_id = str(row["sku_id"])
            permit_id = str(row["permit_id"])

            if target_state == "CONFIRMED":
                conn.execute(
                    "UPDATE quota_pools SET held_qty = held_qty - ?, confirmed_qty = confirmed_qty + ?, "
                    "updated_at = ? WHERE scope_type = 'SKU' AND scope_id = ?;",
                    (qty, qty, now_iso, sku_id),
                )
                if permit_id:
                    conn.execute(
                        "UPDATE quota_pools SET held_qty = held_qty - ?, confirmed_qty = confirmed_qty + ?, "
                        "updated_at = ? WHERE scope_type = 'PERMIT' AND scope_id = ?;",
                        (qty, qty, now_iso, permit_id),
                    )
                conn.execute(
                    "UPDATE shipping_holds SET state = 'CONFIRMED', confirmed_at = ? WHERE hold_id = ?;",
                    (now_iso, hold_id),
                )
            else:  # RELEASED / EXPIRED: refund held units back to the available pool
                conn.execute(
                    "UPDATE quota_pools SET held_qty = held_qty - ?, updated_at = ? "
                    "WHERE scope_type = 'SKU' AND scope_id = ?;",
                    (qty, now_iso, sku_id),
                )
                if permit_id:
                    conn.execute(
                        "UPDATE quota_pools SET held_qty = held_qty - ?, updated_at = ? "
                        "WHERE scope_type = 'PERMIT' AND scope_id = ?;",
                        (qty, now_iso, permit_id),
                    )
                conn.execute(
                    "UPDATE shipping_holds SET state = ?, released_at = ?, release_reason = ? WHERE hold_id = ?;",
                    (target_state, now_iso, release_reason, hold_id),
                )
            conn.execute("COMMIT;")
            refreshed = conn.execute("SELECT * FROM shipping_holds WHERE hold_id = ?;", (hold_id,)).fetchone()
            return dict(refreshed) if refreshed is not None else None
        except Exception:
            try:
                conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()
