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
